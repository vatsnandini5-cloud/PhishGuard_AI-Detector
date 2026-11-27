"""
URL feature extraction for the phishing detector.

The features mirror the columns of the training dataset
(DataFiles/5.urldata.csv from shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques),
so the model sees inputs computed the same way it was trained on.

Feature groups
  * Address bar (offline):   Have_IP, Have_At, URL_Length, URL_Depth, Redirection,
                             https_Domain, TinyURL, Prefix/Suffix
  * Domain (needs WHOIS):    DNS_Record, Domain_Age, Domain_End
  * HTML/JS (fetches page):  iFrame, Mouse_Over, Right_Click, Web_Forwards

"Web_Traffic" from the original dataset is NOT used: it relied on the Alexa rank
API, which was shut down in 2022, so it can no longer be computed for new URLs.

Value convention follows the dataset: 1 usually means "suspicious", 0 "legitimate"
(URL_Depth is a plain count).
"""

from __future__ import annotations

import ipaddress
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime
from urllib.parse import urlparse

FEATURE_NAMES = [
    "Have_IP", "Have_At", "URL_Length", "URL_Depth", "Redirection",
    "https_Domain", "TinyURL", "Prefix/Suffix", "DNS_Record",
    "Domain_Age", "Domain_End", "iFrame", "Mouse_Over", "Right_Click",
    "Web_Forwards",
]

# Features that need no network access (used by the offline model)
OFFLINE_FEATURES = FEATURE_NAMES[:8]

FEATURE_INFO = {
    "Have_IP": "Host is a raw IP address instead of a domain name",
    "Have_At": "URL contains '@' (browser ignores everything before it)",
    "URL_Length": "URL is 54 characters or longer",
    "URL_Depth": "Number of sub-folders in the path",
    "Redirection": "'//' appears again after the protocol",
    "https_Domain": "The word 'https' is used inside the domain name",
    "TinyURL": "Uses a URL-shortening service",
    "Prefix/Suffix": "Domain contains '-' (e.g. paypal-secure.com)",
    "DNS_Record": "No WHOIS/DNS record could be found",
    "Domain_Age": "Domain is younger than 12 months (or age unknown)",
    "Domain_End": "Domain registration ends more than 6 months from now",
    "iFrame": "Page could not be fetched / iframe check",
    "Mouse_Over": "Script changes the status bar on mouse-over",
    "Right_Click": "Right-click is not explicitly disabled (or page unreachable)",
    "Web_Forwards": "More than 2 redirects (or page unreachable)",
}

SHORTENERS = re.compile(
    r"bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im|is\.gd|"
    r"cli\.gs|yfrog\.com|migre\.me|ff\.im|tiny\.cc|url4\.eu|twit\.ac|su\.pr|twurl\.nl|"
    r"snipurl\.com|short\.to|budurl\.com|ping\.fm|post\.ly|just\.as|bkite\.com|"
    r"snipr\.com|fic\.kr|loopt\.us|doiop\.com|short\.ie|kl\.am|wp\.me|rubyurl\.com|"
    r"om\.ly|to\.ly|bit\.do|lnkd\.in|db\.tt|qr\.ae|adf\.ly|bitly\.com|cur\.lv|"
    r"ity\.im|q\.gs|po\.st|bc\.vc|twitthis\.com|u\.to|j\.mp|buzurl\.com|cutt\.us|"
    r"u\.bb|yourls\.org|prettylinkpro\.com|scrnch\.me|filoops\.info|vzturl\.com|"
    r"qr\.net|1url\.com|tweez\.me|v\.gd|link\.zip\.net|rb\.gy|cutt\.ly|shorturl\.at",
    re.IGNORECASE,
)

NETWORK_TIMEOUT = 6  # seconds for WHOIS and page fetch


def normalize_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


# ---------------------------------------------------------------- address bar
def have_ip(url: str) -> int:
    host = urlparse(url).hostname or ""
    try:
        ipaddress.ip_address(host)
        return 1
    except ValueError:
        return 0


def have_at(url: str) -> int:
    return 1 if "@" in url else 0


def url_length(url: str) -> int:
    return 1 if len(url) >= 54 else 0


def url_depth(url: str) -> int:
    return sum(1 for part in urlparse(url).path.split("/") if part)


def redirection(url: str) -> int:
    # "http://" puts '//' at index 5, "https://" at index 6
    return 1 if url.rfind("//") > 7 else 0


def https_domain(url: str) -> int:
    return 1 if "https" in urlparse(url).netloc.lower() else 0


def tiny_url(url: str) -> int:
    return 1 if SHORTENERS.search(url) else 0


def prefix_suffix(url: str) -> int:
    return 1 if "-" in urlparse(url).netloc else 0


# --------------------------------------------------------------------- domain
def _first_date(value):
    if isinstance(value, list):
        value = next((v for v in value if isinstance(v, datetime)), None)
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d-%b-%Y"):
            try:
                return datetime.strptime(value[:19], fmt)
            except ValueError:
                continue
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    return None


def _whois_lookup(host: str):
    import whois  # provided by the "python-whois" package

    return whois.whois(host)


def domain_features(url: str, online: bool = True):
    """Returns (DNS_Record, Domain_Age, Domain_End, details)."""
    host = urlparse(url).hostname or ""
    if not online or not host:
        return 1, 1, 1, {"whois": "skipped (offline mode)"}

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            record = pool.submit(_whois_lookup, host).result(timeout=NETWORK_TIMEOUT)
    except FutureTimeout:
        return 1, 1, 1, {"whois": "timed out"}
    except Exception as exc:  # noqa: BLE001 - any lookup failure = no record
        return 1, 1, 1, {"whois": f"failed: {type(exc).__name__}"}

    created = _first_date(getattr(record, "creation_date", None))
    expires = _first_date(getattr(record, "expiration_date", None))
    if created is None and expires is None:
        return 1, 1, 1, {"whois": "no record"}

    now = datetime.now()
    if created and expires:
        age_flag = 1 if abs((expires - created).days) / 30 < 12 else 0
    else:
        age_flag = 1
    end_flag = 1 if (expires and abs((expires - now).days) / 30 > 6) else 0
    if expires is None:
        end_flag = 1

    details = {
        "whois": "ok",
        "created": created.strftime("%Y-%m-%d") if created else None,
        "expires": expires.strftime("%Y-%m-%d") if expires else None,
    }
    return 0, age_flag, end_flag, details


# ------------------------------------------------------------------- html/js
def fetch_page(url: str, online: bool = True):
    if not online:
        return None
    try:
        import requests

        return requests.get(
            url,
            timeout=NETWORK_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0 (PhishingDetector/1.0)"},
            allow_redirects=True,
        )
    except Exception:  # noqa: BLE001
        return None


def html_features(response):
    """Returns (iFrame, Mouse_Over, Right_Click, Web_Forwards).

    Encoded the same way as the training data: an unreachable page counts as 1
    for every feature in this group.
    """
    if response is None:
        return 1, 1, 1, 1
    text = response.text or ""
    iframe = 0 if text else 1
    mouse_over = 1 if re.search(r"<script>.+onmouseover.+</script>", text, re.S) else 0
    right_click = 0 if re.search(r"event\.button ?== ?2", text) else 1
    forwards = 0 if len(response.history) <= 2 else 1
    return iframe, mouse_over, right_click, forwards


# ------------------------------------------------------------------- public
def extract_features(url: str, online: bool = True) -> dict:
    """Extract every model feature for a URL.

    Returns {"url", "features": {name: value}, "vector": [...], "details": {...}}
    """
    url = normalize_url(url)
    feats = {
        "Have_IP": have_ip(url),
        "Have_At": have_at(url),
        "URL_Length": url_length(url),
        "URL_Depth": url_depth(url),
        "Redirection": redirection(url),
        "https_Domain": https_domain(url),
        "TinyURL": tiny_url(url),
        "Prefix/Suffix": prefix_suffix(url),
    }
    dns, age, end, whois_details = domain_features(url, online)
    feats.update({"DNS_Record": dns, "Domain_Age": age, "Domain_End": end})

    response = fetch_page(url, online)
    iframe, mouse, right, fwd = html_features(response)
    feats.update({"iFrame": iframe, "Mouse_Over": mouse,
                  "Right_Click": right, "Web_Forwards": fwd})

    details = {
        **whois_details,
        "page_fetched": response is not None,
        "status_code": getattr(response, "status_code", None),
        "online_checks": online,
    }
    return {
        "url": url,
        "features": feats,
        "vector": [feats[name] for name in FEATURE_NAMES],
        "details": details,
    }


def red_flags(url: str) -> list[str]:
    """Simple human-readable warnings, shown alongside the model's verdict."""
    url = normalize_url(url)
    host = (urlparse(url).hostname or "").lower()
    flags = []
    if have_ip(url):
        flags.append("Uses an IP address instead of a domain name")
    if have_at(url):
        flags.append("Contains '@', which can hide the real destination")
    if tiny_url(url):
        flags.append("Uses a link shortener, so the real destination is hidden")
    if prefix_suffix(url):
        flags.append("Domain has a hyphen, common in look-alike domains")
    if https_domain(url):
        flags.append("Puts 'https' inside the domain name to look secure")
    if redirection(url):
        flags.append("Has an extra '//' redirect inside the URL")
    if host.count(".") >= 4:
        flags.append("Unusually many sub-domains")
    if url.lower().startswith("http://"):
        flags.append("Not using HTTPS")
    if re.search(r"login|verify|update|secure|account|banking|signin|wallet", url, re.I):
        flags.append("Contains words often used in credential-phishing links")
    return flags
