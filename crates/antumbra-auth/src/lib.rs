//! The JWT token contract for the antumbra networked surface: the MCP runtime
//! surface and the hosted-onboarding control plane.
//!
//! The shared seam between the **issuer** (the offline mint, or the hosted
//! control plane) and the **verifier** (the MCP server). A client proves its
//! identity with a signed JWT whose claims carry the `tenant` and `user`; the
//! server verifies the signature (and expiry) and binds those claims as `$auth`
//! binding the same `(tenant, user)` the engine's record-access `SIGNIN` expects.
//! There is no token-to-identity lookup table: the verified token *is* the
//! identity, so a leaked token grants exactly its claimed scope and nothing
//! wider. The signer holds the key (a symmetric secret for HS256, or the auth
//! service's RSA private key for RS256); the server only ever verifies.

use jsonwebtoken::{
    decode, encode, get_current_timestamp, Algorithm, DecodingKey, EncodingKey, Header, Validation,
};
use serde::{Deserialize, Serialize};

pub mod unverified;

/// The verified identity carried by a request's bearer token: what becomes
/// `$auth.tenant` / `$auth.user` for the session.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Identity {
    pub tenant: String,
    pub user: String,
}

/// A verified token's identity and whether it may operate the substrate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Access {
    pub identity: Identity,
    /// The token's own id, when it carries one: what a revocation names.
    pub jti: Option<String>,
    /// When the token expires, as seconds since the epoch.
    pub expires_at: u64,
    /// Minted with `--operator`: the token may read the substrate's own state
    /// (shadows, boundaries, the loop) and act on it from the console. Kept out
    /// of [`Identity`], which keys the server's per-identity caches, so an
    /// operator token and a plain one for the same user share a server and the
    /// role is checked on each request.
    pub operator: bool,
    /// Minted with `--only`: the tools this token may call, and nothing else
    /// on the server. `None` is a full token. Whoever reads an [`Access`] has
    /// to heed it; what hands out an [`Identity`] alone refuses such a token.
    pub only: Option<Vec<String>>,
}

impl Access {
    /// This access, when it is not limited to some tools.
    pub fn whole(self) -> Result<Self, AuthError> {
        if self.only.is_some() {
            return Err(AuthError::Invalid("a limited token".into()));
        }
        Ok(self)
    }
}

/// The claims the server requires. `tenant` and `user` become `$auth`; `exp` is
/// validated by the library. `operator` is absent from every token minted
/// before it existed, which reads as not an operator. Any other claims in the
/// token are ignored.
#[derive(Debug, Deserialize)]
struct Claims {
    tenant: String,
    user: String,
    #[serde(default)]
    operator: bool,
    /// The token's own id, which a revocation names. Every mint sets one; a
    /// token from before ids were added carries none and cannot be revoked
    /// short of rotating the key.
    #[serde(default)]
    jti: Option<String>,
    #[serde(default)]
    only: Option<Vec<String>>,
    exp: u64,
}

/// The claims a minted token carries (the inverse of [`Claims`]). `aud` is set
/// only by the RS256 (hosted) mint so a token can be scoped to one server; the
/// HS256 mint omits it (the offline verifier opts out of audience by default).
/// `iat` is a forward hook (issuance time, for rotation and debugging); `jti`
/// is the id the revocation list keys on, which the verifier hands back in
/// [`Access`] for the server to check.
#[derive(Debug, Serialize)]
struct MintClaims<'a> {
    tenant: &'a str,
    user: &'a str,
    exp: u64,
    iat: u64,
    jti: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    aud: Option<&'a str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    operator: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    only: Option<&'a [String]>,
}

impl<'a> MintClaims<'a> {
    fn new(tenant: &'a str, user: &'a str, ttl: std::time::Duration, aud: Option<&'a str>) -> Self {
        let now = get_current_timestamp();
        Self {
            tenant,
            user,
            exp: now + ttl.as_secs(),
            iat: now,
            jti: uuid::Uuid::new_v4().simple().to_string(),
            aud,
            operator: false,
            only: None,
        }
    }
}

/// Mint a long-lived, scope-bound HS256 token for a non-interactive client (a
/// lifecycle hook), valid for `ttl` from now. The token **is** the identity (no
/// lookup table), so it grants exactly `(tenant, user)` and nothing wider, and it
/// verifies through the same [`JwtVerifier::verify`] path. `ttl` is finite on
/// purpose: a hook token is long-lived, not a non-expiring standing key (the
/// verifier requires `exp`). This is the offline / self-hosted mint, signed with
/// the server's own symmetric secret; an RS256 deployment mints via its auth
/// service's private key instead.
pub fn mint_hs256(
    secret: &[u8],
    tenant: &str,
    user: &str,
    ttl: std::time::Duration,
) -> Result<String, AuthError> {
    sign_hs256(secret, MintClaims::new(tenant, user, ttl, None))
}

/// [`mint_hs256`] for the substrate's operator: the token also carries the
/// `operator` claim ([`Access::operator`]). Only the self-hosted mint offers
/// it; the hosted RS256 mint never does.
pub fn mint_hs256_operator(
    secret: &[u8],
    tenant: &str,
    user: &str,
    ttl: std::time::Duration,
) -> Result<String, AuthError> {
    sign_hs256(
        secret,
        MintClaims {
            operator: true,
            ..MintClaims::new(tenant, user, ttl, None)
        },
    )
}

/// [`mint_hs256`] for a device that should reach little: the token may call
/// the tools named in `only` and use no other route ([`Access::only`]).
pub fn mint_hs256_limited(
    secret: &[u8],
    tenant: &str,
    user: &str,
    ttl: std::time::Duration,
    only: &[String],
) -> Result<String, AuthError> {
    if only.is_empty() {
        return Err(AuthError::Invalid("a limited token names its tools".into()));
    }
    sign_hs256(
        secret,
        MintClaims {
            only: Some(only),
            ..MintClaims::new(tenant, user, ttl, None)
        },
    )
}

fn sign_hs256(secret: &[u8], claims: MintClaims<'_>) -> Result<String, AuthError> {
    if claims.tenant.trim().is_empty() || claims.user.trim().is_empty() {
        return Err(AuthError::Invalid("empty tenant/user".into()));
    }
    encode(
        &Header::new(Algorithm::HS256),
        &claims,
        &EncodingKey::from_secret(secret),
    )
    .map_err(|e| AuthError::Invalid(e.to_string()))
}

/// Mint a scope-bound **RS256** token signed with the auth service's RSA private
/// key: the asymmetric, hosted counterpart to [`mint_hs256`].
/// The control plane (the issuer) holds the private key and mints on signup /
/// login; the MCP server only ever verifies, with the matching public key
/// ([`JwtVerifier::rs256_pem`]). Pass the server's `audience` so a token minted
/// for a different service is rejected even under the same key. `ttl` is finite
/// (the verifier requires `exp`).
pub fn mint_rs256(
    private_pem: &[u8],
    tenant: &str,
    user: &str,
    ttl: std::time::Duration,
    audience: Option<&str>,
) -> Result<String, AuthError> {
    if tenant.trim().is_empty() || user.trim().is_empty() {
        return Err(AuthError::Invalid("empty tenant/user".into()));
    }
    let key =
        EncodingKey::from_rsa_pem(private_pem).map_err(|e| AuthError::Invalid(e.to_string()))?;
    encode(
        &Header::new(Algorithm::RS256),
        &MintClaims::new(tenant, user, ttl, audience),
        &key,
    )
    .map_err(|e| AuthError::Invalid(e.to_string()))
}

/// Why a token was rejected. Kept coarse on purpose: the wire response should
/// not reveal which check failed.
#[derive(Debug)]
pub enum AuthError {
    /// No `Authorization: Bearer <jwt>` header, or it was malformed.
    Missing,
    /// Signature, expiry, audience, or required claims rejected.
    Invalid(String),
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::Missing => write!(f, "missing or malformed bearer token"),
            // The detail is for server-side logs only; the wire response is a
            // fixed string (see `http::unauthorized`), so it never leaks.
            AuthError::Invalid(reason) => write!(f, "invalid bearer token: {reason}"),
        }
    }
}

impl std::error::Error for AuthError {}

/// Verifies bearer JWTs against a configured key and extracts the [`Identity`].
pub struct JwtVerifier {
    key: DecodingKey,
    validation: Validation,
}

impl JwtVerifier {
    /// HS256 with a shared secret (symmetric, the simplest deployment; the
    /// signer and verifier share the secret).
    pub fn hs256(secret: &[u8]) -> Self {
        let mut validation = Validation::new(Algorithm::HS256);
        // Expiry is mandatory: a non-expiring memory token is a standing key.
        validation.set_required_spec_claims(&["exp"]);
        // Audience is opt-in (see `with_audience`); without it, don't reject a
        // token merely for carrying an `aud` claim meant for another verifier.
        validation.validate_aud = false;
        Self {
            key: DecodingKey::from_secret(secret),
            validation,
        }
    }

    /// RS256 with a PEM-encoded RSA public key (asymmetric, the signer holds
    /// the private key, this server only ever verifies).
    pub fn rs256_pem(pem: &[u8]) -> anyhow::Result<Self> {
        let key = DecodingKey::from_rsa_pem(pem)?;
        let mut validation = Validation::new(Algorithm::RS256);
        validation.set_required_spec_claims(&["exp"]);
        validation.validate_aud = false;
        Ok(Self { key, validation })
    }

    /// Require an audience (this server's identifier) so a token minted for a
    /// different service is rejected even if signed by the same key.
    #[must_use]
    pub fn with_audience(mut self, aud: &str) -> Self {
        self.validation.validate_aud = true;
        self.validation.set_audience(&[aud]);
        self
    }

    /// Verify a raw token string and return its identity. A limited token is
    /// refused: the identity alone would not say that it is one.
    pub fn verify(&self, token: &str) -> Result<Identity, AuthError> {
        self.verify_access(token)?.whole().map(|a| a.identity)
    }

    /// Verify a raw token string and return its identity and role.
    pub fn verify_access(&self, token: &str) -> Result<Access, AuthError> {
        let data = decode::<Claims>(token, &self.key, &self.validation)
            .map_err(|e| AuthError::Invalid(e.to_string()))?;
        let c = data.claims;
        if c.tenant.trim().is_empty() || c.user.trim().is_empty() {
            return Err(AuthError::Invalid("empty tenant/user claim".into()));
        }
        Ok(Access {
            identity: Identity {
                tenant: c.tenant,
                user: c.user,
            },
            jti: c.jti,
            expires_at: c.exp,
            operator: c.operator,
            only: c.only,
        })
    }

    /// Extract and verify from an `Authorization` header value
    /// (`Bearer <jwt>`, case-insensitive scheme).
    pub fn verify_header(&self, header: Option<&str>) -> Result<Identity, AuthError> {
        self.verify_header_access(header)?
            .whole()
            .map(|a| a.identity)
    }

    /// [`Self::verify_header`], with the token's role.
    pub fn verify_header_access(&self, header: Option<&str>) -> Result<Access, AuthError> {
        let raw = header.ok_or(AuthError::Missing)?;
        let token = raw
            .strip_prefix("Bearer ")
            .or_else(|| raw.strip_prefix("bearer "))
            .ok_or(AuthError::Missing)?;
        self.verify_access(token.trim())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[derive(Serialize)]
    struct EncClaims {
        tenant: String,
        user: String,
        exp: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        aud: Option<String>,
    }

    const SECRET: &[u8] = b"a-test-signing-secret-not-for-prod";

    fn mint(tenant: &str, user: &str, exp: u64, aud: Option<&str>) -> Result<String> {
        let claims = EncClaims {
            tenant: tenant.into(),
            user: user.into(),
            exp,
            aud: aud.map(Into::into),
        };
        Ok(encode(
            &Header::new(Algorithm::HS256),
            &claims,
            &EncodingKey::from_secret(SECRET),
        )?)
    }

    fn future() -> u64 {
        get_current_timestamp() + 3600
    }

    #[test]
    fn valid_token_yields_identity() -> Result<()> {
        let v = JwtVerifier::hs256(SECRET);
        let id = v.verify(&mint("ws:1", "user:a", future(), None)?)?;
        assert_eq!(
            id,
            Identity {
                tenant: "ws:1".into(),
                user: "user:a".into()
            }
        );
        Ok(())
    }

    #[test]
    fn a_limited_token_is_never_taken_for_an_identity() -> Result<()> {
        let v = JwtVerifier::hs256(SECRET);
        let ttl = std::time::Duration::from_secs(60);
        let only = ["recall_memories".to_string()];
        let limited = mint_hs256_limited(SECRET, "ws:1", "user:phone", ttl, &only)?;
        assert!(v.verify(&limited).is_err());
        assert!(v.verify_header(Some(&format!("Bearer {limited}"))).is_err());
        assert_eq!(v.verify_access(&limited)?.only.as_deref(), Some(&only[..]));
        assert!(mint_hs256_limited(SECRET, "ws:1", "user:phone", ttl, &[]).is_err());
        assert!(v
            .verify_access(&mint_hs256(SECRET, "ws:1", "user:a", ttl)?)?
            .only
            .is_none());
        Ok(())
    }

    #[test]
    fn wrong_secret_is_rejected() -> Result<()> {
        let other = JwtVerifier::hs256(b"a-different-secret");
        let err = other.verify(&mint("ws:1", "user:a", future(), None)?);
        assert!(matches!(err, Err(AuthError::Invalid(_))));
        Ok(())
    }

    // A throwaway RSA-2048 keypair for the asymmetric mint↔verify round-trip:
    // the control plane (issuer) signs with the private key, the MCP server
    // verifies with the public key. Test-only, never a real credential.
    const RS_PRIV: &[u8] = b"-----BEGIN PRIVATE KEY-----
MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQDMRax89LGXOtI6
2/wNDH9gV2AvSTetDqsPIAX0JsCVRWt/XqWm/F/mJrfbgsmjlLVWy8PJWl0+hdtu
wo93naG4DyWJW+8AEX8AL1HjrPBimWe3+qXBFxvPVygNqT2PvGYmO7X+jtHXEKvR
aVcOnOByukLaXuSQVaRa40VFjBIU0WKBlU72apuPAtoB9taZ6roz7rJ8iTGE4DYt
0LflF5LjQb6IjANfEAPcZICt0ufzD6OgG+1peuhqgwZErWfQgZ9eOOT2O9SdEB5z
nc/l1LR/F94WhOO29JTGohVN46gdcEkS9/FGBBi5/4p3L74LcpJPAnIKWv2jpD2n
q0NVpW13AgMBAAECggEAUHJ4FdYAQsDFnqyYPUNYvsZqePTq2lrWf2RrM9Y3LhJi
3YyWzIbD9c31xpthcezU5dPlzVyrMD5jRuGUwtTvpZ9BdzEflPVPAPGh3Hp1ST+F
G2247ax+JU/71DV8qyjVSeVmLVRty7cjE5vaz0R1GHnGbl3EwhsYWTr8QwGA9XU0
qWwDnBcBDpSuqM3S3FgbfE6xKzOtEIsmtwwVHi112qlWcSXFrSSFwm7l5/0huURV
6dAyeugDUWvZTjTZ/+liCsmpEbw4ftxeMLMONaDvQIQN2fgBvvGCBwJI/8PnV3vG
nGI//3ECD9ru1pjsqLngcA8ugpoT+FpN4IG5WLJ94QKBgQDkvIUbmLn9TkrvVgki
FHoOl3Y1uVYqYnYhaKc1GigMU2VJkW5NP6m19KEw13vkdc+KwZEzzxZIN1LmwCPc
TfFlqjCFs7/Urtvvnl3bnw1o2KrhXiR1JQrcoLDzwkid8Q6mEQ66MiEgDkBjLaOu
rkWOGByBgwujTDEkxsbv9XlJvwKBgQDknqvkppDjEoozBfH+S13n7qebJ3z6hAgN
fOgqUN8FTRO7gHebE0wCz9AVbXMvduv0oAiW77pmYUIl4otoWc3M/klcRTB1BOix
Eu5vD/oCu9ZHoCMO57yFOIa+YNjryer9NLm9ow/jTC5BUYYn5/jQJGnkNjWZM57q
Wh8Vy+4aSQKBgQDQNCFdG0nAnnFrJX8uvEDV41xATrF15yXsBxycI3Dst0RtEKm8
OwS5kTDgCmTFcc82WDdZV1jK50DYtXBu6aufhKiiKxmj+H5NwHNio4ZLN11jwpOg
5dTbOpGXb/M1gOR6mPA038hzK0XEgRiKuiqpypy37pa7T3E0LpOKfICodQKBgQDI
OkemDFPc7EHpig11gCCQny5f7ufAqJ484eacGRQamnTrxQn74Zyy4bsG6UL2kRr6
tqaPOwpv3EKI167tB6n9HcC2dUqJUnFRlJkK4F1Aw65aMOBDj6ZGr0kjt8KET+Xl
OaZrdkLV+cSRJItwq/P4p8uuOeQbd2B5M9EB0AeLMQKBgGQVVr40SZlQmMntXszm
0otGkCBvq5kMmhPFWt+zM8ZeAjf9lOIiYdrDNxje2HpK+6nzfLLwTwdwh31bWcvV
NYpgHMsZXpcBVVAT3Nm6eP8OaPsCB/tzMfRWN5GlrqoqprsIl88tSnpmvQ0KVS9l
nDEh0mKr23w08IOzqgciZR8L
-----END PRIVATE KEY-----
";
    const RS_PUB: &[u8] = b"-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAzEWsfPSxlzrSOtv8DQx/
YFdgL0k3rQ6rDyAF9CbAlUVrf16lpvxf5ia324LJo5S1VsvDyVpdPoXbbsKPd52h
uA8liVvvABF/AC9R46zwYplnt/qlwRcbz1coDak9j7xmJju1/o7R1xCr0WlXDpzg
crpC2l7kkFWkWuNFRYwSFNFigZVO9mqbjwLaAfbWmeq6M+6yfIkxhOA2LdC35ReS
40G+iIwDXxAD3GSArdLn8w+joBvtaXroaoMGRK1n0IGfXjjk9jvUnRAec53P5dS0
fxfeFoTjtvSUxqIVTeOoHXBJEvfxRgQYuf+Kdy++C3KSTwJyClr9o6Q9p6tDVaVt
dwIDAQAB
-----END PUBLIC KEY-----
";

    #[test]
    fn rs256_mint_verifies_against_the_server_public_key() -> Result<()> {
        use std::time::Duration;
        let token = mint_rs256(
            RS_PRIV,
            "ws:1",
            "user:a",
            Duration::from_secs(3600),
            Some("antumbra"),
        )?;
        // The MCP server verifies the issuer's token with the matching public key.
        let v = JwtVerifier::rs256_pem(RS_PUB)?.with_audience("antumbra");
        assert_eq!(
            v.verify(&token)?,
            Identity {
                tenant: "ws:1".into(),
                user: "user:a".into()
            }
        );
        // A token minted for a different audience is rejected under the same key.
        let mismatched = mint_rs256(
            RS_PRIV,
            "ws:1",
            "user:a",
            Duration::from_secs(3600),
            Some("other"),
        )?;
        assert!(matches!(v.verify(&mismatched), Err(AuthError::Invalid(_))));
        // An empty scope is refused at mint time.
        assert!(mint_rs256(RS_PRIV, "", "user:a", Duration::from_secs(60), None).is_err());
        Ok(())
    }

    #[test]
    fn expired_token_is_rejected() -> Result<()> {
        let v = JwtVerifier::hs256(SECRET);
        // Well past the library's default 60s expiry leeway.
        let past = get_current_timestamp() - 7200;
        let err = v.verify(&mint("ws:1", "user:a", past, None)?);
        assert!(matches!(err, Err(AuthError::Invalid(_))));
        Ok(())
    }

    #[test]
    fn missing_claim_is_rejected() -> Result<()> {
        // A token with no tenant/user claim fails to deserialize into Claims.
        #[derive(Serialize)]
        struct Thin {
            exp: u64,
        }
        let token = encode(
            &Header::new(Algorithm::HS256),
            &Thin { exp: future() },
            &EncodingKey::from_secret(SECRET),
        )?;
        let v = JwtVerifier::hs256(SECRET);
        assert!(matches!(v.verify(&token), Err(AuthError::Invalid(_))));
        Ok(())
    }

    #[test]
    fn empty_claim_is_rejected() -> Result<()> {
        let v = JwtVerifier::hs256(SECRET);
        assert!(matches!(
            v.verify(&mint("ws:1", "", future(), None)?),
            Err(AuthError::Invalid(_))
        ));
        Ok(())
    }

    #[test]
    fn audience_must_match_when_required() -> Result<()> {
        let v = JwtVerifier::hs256(SECRET).with_audience("antumbra");
        assert!(v
            .verify(&mint("ws:1", "user:a", future(), Some("antumbra"))?)
            .is_ok());
        assert!(matches!(
            v.verify(&mint("ws:1", "user:a", future(), Some("other-service"))?),
            Err(AuthError::Invalid(_))
        ));
        Ok(())
    }

    #[test]
    fn a_minted_token_verifies_to_its_identity() -> Result<()> {
        let token = mint_hs256(
            SECRET,
            "ws:1",
            "user:a",
            std::time::Duration::from_secs(3600),
        )?;
        let id = JwtVerifier::hs256(SECRET).verify(&token)?;
        assert_eq!(
            id,
            Identity {
                tenant: "ws:1".into(),
                user: "user:a".into()
            }
        );
        Ok(())
    }

    #[test]
    fn a_minted_token_is_rejected_by_a_different_secret() -> Result<()> {
        let token = mint_hs256(
            SECRET,
            "ws:1",
            "user:a",
            std::time::Duration::from_secs(3600),
        )?;
        let other = JwtVerifier::hs256(b"a-different-secret");
        assert!(matches!(other.verify(&token), Err(AuthError::Invalid(_))));
        Ok(())
    }

    /// The verifier hands back the token's own id and expiry, so a server can
    /// hold the id against its denylist and say when the token ends.
    #[test]
    fn a_verified_token_carries_its_id_and_expiry() -> Result<(), AuthError> {
        let token = mint_hs256(
            SECRET,
            "ws:a",
            "user:a",
            std::time::Duration::from_secs(600),
        )
        .map_err(|e| AuthError::Invalid(e.to_string()))?;
        let access = JwtVerifier::hs256(SECRET).verify_access(&token)?;
        let Some(jti) = &access.jti else {
            return Err(AuthError::Invalid("a minted token carries an id".into()));
        };
        assert_eq!(jti.len(), 32, "a simple uuid");
        let now = get_current_timestamp();
        assert!(access.expires_at > now && access.expires_at <= now + 600);
        Ok(())
    }

    #[test]
    fn minted_tokens_carry_unique_jti_and_an_issuance_time() -> Result<()> {
        #[derive(Deserialize)]
        struct Hooks {
            iat: u64,
            jti: String,
        }
        let ttl = std::time::Duration::from_secs(3600);
        let decode_hooks = |token: &str| -> Result<Hooks> {
            let mut v = Validation::new(Algorithm::HS256);
            v.set_required_spec_claims(&["exp"]);
            Ok(decode::<Hooks>(token, &DecodingKey::from_secret(SECRET), &v)?.claims)
        };
        let a = decode_hooks(&mint_hs256(SECRET, "ws:1", "user:a", ttl)?)?;
        let b = decode_hooks(&mint_hs256(SECRET, "ws:1", "user:a", ttl)?)?;
        assert_ne!(a.jti, b.jti, "every mint gets its own token id");
        let now = get_current_timestamp();
        assert!(a.iat <= now && a.iat > now - 60, "iat is the mint time");
        Ok(())
    }

    #[test]
    fn only_a_token_minted_as_operator_is_one() -> Result<()> {
        let ttl = std::time::Duration::from_secs(3600);
        let v = JwtVerifier::hs256(SECRET);
        let plain = v.verify_access(&mint_hs256(SECRET, "ws:1", "user:a", ttl)?)?;
        assert!(!plain.operator);
        let operator = v.verify_access(&mint_hs256_operator(SECRET, "ws:1", "user:a", ttl)?)?;
        assert!(operator.operator);
        assert_eq!(
            operator.identity, plain.identity,
            "the role is not part of the identity"
        );
        // A token minted before the claim existed carries no `operator` at all.
        let older = v.verify_header_access(Some(&format!(
            "Bearer {}",
            mint("ws:1", "user:a", future(), None)?
        )))?;
        assert!(!older.operator);
        assert!(mint_hs256_operator(SECRET, "ws:1", " ", ttl).is_err());
        Ok(())
    }

    #[test]
    fn minting_an_empty_scope_is_refused() -> Result<()> {
        assert!(matches!(
            mint_hs256(SECRET, "ws:1", "  ", std::time::Duration::from_secs(60)),
            Err(AuthError::Invalid(_))
        ));
        Ok(())
    }

    #[test]
    fn header_parsing() -> Result<()> {
        let v = JwtVerifier::hs256(SECRET);
        let token = mint("ws:1", "user:a", future(), None)?;
        assert!(v.verify_header(Some(&format!("Bearer {token}"))).is_ok());
        assert!(v.verify_header(Some(&format!("bearer {token}"))).is_ok());
        assert!(matches!(
            v.verify_header(Some(&token)),
            Err(AuthError::Missing)
        ));
        assert!(matches!(v.verify_header(None), Err(AuthError::Missing)));
        Ok(())
    }
}
