"""Domain exceptions. Messages must never contain raw upstream bodies (security hygiene)."""


class QuantError(Exception):
    """Base."""


class FencingTokenError(QuantError):
    """A stale worker tried to commit with an expired/mismatched lease or fence token.

    Mapped to HTTP 409 Conflict at the API layer. The new lease holder's data
    must never be overwritten by the stale worker.
    """

    def __init__(self, job_id: str, reason: str = "lease_or_fence_mismatch"):
        self.job_id = job_id
        self.reason = reason
        super().__init__(f"FencingTokenError: job {job_id} rejected ({reason})")


class LeaseLostError(FencingTokenError):
    pass


class SSRFViolation(QuantError):
    pass


class ResponseCapExceeded(QuantError):
    pass


class DecompressionBomb(QuantError):
    pass


class XmlSecurityViolation(QuantError):
    pass


class AntiBotDetected(QuantError):
    """403/CAPTCHA/Turnstile/DataDome/paywall. NEVER bypassed - job goes to `blocked`."""


class RobotsDisallowed(QuantError):
    pass
