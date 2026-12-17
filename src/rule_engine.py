"""Context-aware heuristic rules for CyberShield.

Rule scores are heuristic indicators, not probabilities. Keep this engine in
shadow mode until it passes regression tests and evaluation on held-out data.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class RuleMatch:
    rule_name: str
    category: str
    severity: str
    score: int
    evidence: str
    explanation: str


@dataclass
class RuleEngineResult:
    triggered_rules: List[RuleMatch] = field(default_factory=list)
    category_scores: Dict[str, int] = field(default_factory=dict)
    threat_score: int = 0
    risk_level: str = "LOW"
    detected_categories: List[str] = field(default_factory=list)
    summary: str = "No suspicious rule patterns detected."


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip() if isinstance(text, str) else ""


def _hits(patterns: List[str], text: str) -> List[str]:
    out = []
    for pattern in patterns:
        m = re.search(pattern, text, re.I)
        if m and m.group(0) not in out:
            out.append(m.group(0).strip())
    return out


def _near(text: str, first: List[str], second: List[str], window: int = 220) -> bool:
    a = [m.span() for p in first for m in re.finditer(p, text, re.I)]
    b = [m.span() for p in second for m in re.finditer(p, text, re.I)]
    return any(max(0, max(x[0], y[0]) - min(x[1], y[1])) <= window for x in a for y in b)


def _result(name: str, category: str, severity: str, score: int,
            evidence: List[str], explanation: str) -> List[RuleMatch]:
    if not evidence:
        return []
    return [RuleMatch(name, category, severity, score,
                      "Matched evidence: " + "; ".join(evidence), explanation)]


# 1. Credential theft

def detect_credential_theft(text: str) -> List[RuleMatch]:
    s = _norm(text)
    creds = [r"\bpasswords?\b", r"\bpassphrases?\b", r"\botps?\b", r"\bpins?\b",
             r"\b(?:login|logon)\s+credentials?\b", r"\b(?:login|logon)\s+details\b",
             r"\bsecurity\s+codes?\b", r"\bverification\s+codes?\b",
             r"\baccess\s+codes?\b", r"\baccount\s+numbers?\b",
             r"\b(?:bank|account)\s+details\b", r"\b(?:credit|debit)\s+card\s+details\b",
             r"\buser\s+id\b"]
    if not _hits(creds, s):
        return []

    warnings = [r"\b(?:never|do not|don't)\s+(?:share|send|provide|disclose)\b[^.!?]{0,100}\b(?:passwords?|otps?|pins?|credentials?|security codes?|verification codes?)\b",
                r"\b(?:we|our team|the bank|the company)\s+will never ask for\b[^.!?]{0,80}\b(?:passwords?|otps?|pins?|credentials?)\b"]
    warning_found = bool(_hits(warnings, s))
    action_text = s
    for p in warnings:
        action_text = re.sub(p, " ", action_text, flags=re.I)

    direct = [r"\b(?:send|share|provide|submit|disclose|reply with)\b[^.!?]{0,100}\b(?:password|passphrase|otp|pin|credentials?|account details|account number|login details|security code)\b",
              r"\b(?:password|passphrase|otp|pin|credentials?|account details|account number|login details|security code)\b[^.!?]{0,100}\b(?:send|share|provide|submit|disclose|reply with)\b"]
    workflow = [r"\b(?:verify|confirm|validate|restore|unlock|update)\b[^.!?]{0,100}\b(?:account|identity|login|credentials?|password|personal information|account information)\b",
                r"\b(?:click|follow|open)\b[^.!?]{0,100}\b(?:link|button|url)\b[^.!?]{0,100}\b(?:account|identity|login|verify|confirm)\b",
                r"\b(?:enter|submit|provide)\b[^.!?]{0,100}\b(?:login|logon|account|security|verification)\b[^.!?]{0,50}\b(?:details|information|credentials|number|code)\b"]
    found = _hits(direct, action_text) + _hits(workflow, action_text)
    if not found:
        return []
    if warning_found:
        found.append("separate security warning also present")
    return _result("credential_request", "credential_theft", "HIGH", 65, found,
                   "The message appears to request credentials or sensitive account information. Verify the sender and destination independently.")


# 2. Financial scam

def detect_financial_scam(text: str) -> List[RuleMatch]:
    s = _norm(text)
    actions = [r"\b(?:pay|payment|transfer|send|deposit|remit|wire)\b",
               r"\b(?:bank|account)\s+details\b", r"\bbeneficiary\s+(?:account|details|number)\b",
               r"\b(?:release|process|claim)\s+(?:the\s+)?(?:funds|inheritance|prize|refund|grant)\b"]
    context = [r"\b(?:advance|processing|registration|activation|clearance|release|customs|inheritance)\s+fee\b",
               r"\brefundable\s+(?:registration|processing|security)\s+fee\b",
               r"\bguaranteed\s+(?:returns?|profits?|income)\b",
               r"\bclaim\s+(?:your\s+)?(?:prize|reward|refund|inheritance|grant)\b",
               r"\b(?:unexpected|pending)\s+refund\b", r"\bdouble\s+your\s+money\b",
               r"\b(?:investment|trading)\s+(?:opportunity|scheme)\b",
               r"\b(?:new|alternate|personal)\s+(?:bank\s+)?account\b",
               r"\b(?:urgent|immediate)\s+(?:payment|transfer|deposit)\b",
               r"\b(?:inheritance|beneficiary|next of kin)\b",
               r"\b(?:release|transfer)\s+(?:the\s+)?(?:funds|estate|inheritance)\b"]
    a, c = _hits(actions, s), _hits(context, s)
    if not a or not c or not _near(s, actions, context, 260):
        return []
    return _result("suspicious_financial_request", "financial_scam", "HIGH", 65, a[:2] + c[:3],
                   "A financial action appears alongside an advance-fee, unexpected-funds, suspicious-investment, or beneficiary context.")


# 3. Authority impersonation

def detect_authority_impersonation(text: str) -> List[RuleMatch]:
    s = _norm(text)
    authority = [r"\b(?:your\s+)?bank(?:'s)?\s+(?:security|fraud|verification|compliance)\s+(?:team|department|officer)\b",
                r"\b(?:police|cyber\s+crime\s+(?:unit|department)|law enforcement)\b",
                r"\b(?:income tax department|tax authority|customs department|immigration department)\b",
                r"\b(?:court|judiciary|government agency|regulatory authority)\b",
                r"\b(?:microsoft|apple|google|amazon)\s+(?:support|security|account)\s+(?:team|department)\b",
                r"\b(?:it|technical)\s+support\s+(?:team|department|agent)\b"]
    actions = [r"\b(?:verify|confirm|update|submit)\s+(?:your\s+)?(?:account|identity|details|documents)\b",
               r"\b(?:pay|transfer|send)\s+(?:the\s+)?(?:fine|penalty|fee)\b",
               r"\baccount\s+(?:will be|has been)\s+(?:blocked|suspended|closed)\b",
               r"\b(?:legal action|arrest warrant|account restriction)\b",
               r"\b(?:share|send|provide)\s+(?:your\s+)?(?:otp|password|pin|credentials)\b",
               r"\b(?:install|download)\s+(?:this\s+)?(?:application|app|software)\b",
               r"\b(?:remote access|screen sharing)\b"]
    a, x = _hits(authority, s), _hits(actions, s)
    if not a or not x or not _near(s, authority, actions, 260):
        return []
    return _result("authority_impersonation", "authority_impersonation", "HIGH", 60, a[:2] + x[:3],
                   "An institutional or support identity appears near a request for sensitive information, payment, software installation, or account action.")


# 4. Urgency manipulation

def detect_urgency_manipulation(text: str) -> List[RuleMatch]:
    s = _norm(text)
    urgency = [r"\bimmediately\b", r"\burgent(?:ly)?\b",
               r"\bwithin\s+\d+\s+(?:minutes?|hours?|days?)\b",
               r"\b(?:today|right now|without delay)\b", r"\blast chance\b",
               r"\bfinal warning\b", r"\bact now\b",
               r"\bexpires?\s+(?:today|soon|in\s+\d+\s+(?:hours?|minutes?))\b"]
    threats = [r"\baccount\s+(?:will be|may be)\s+(?:blocked|suspended|closed|deleted)\b",
               r"\b(?:legal action|arrest|prosecution|penalty)\b",
               r"\b(?:lose|forfeit)\s+(?:your\s+)?(?:account|money|access|benefits)\b",
               r"\b(?:do not|don't|never)\s+contact\s+(?:anyone|the bank|support|it)\b",
               r"\b(?:payment|service|access)\s+(?:will be|may be)\s+(?:stopped|terminated|suspended)\b",
               r"\b(?:offer|claim|access)\s+(?:will\s+)?expire\b"]
    u, t = _hits(urgency, s), _hits(threats, s)
    if not u or not t or not _near(s, urgency, threats, 220):
        return []
    return _result("coercive_urgency", "urgency_manipulation", "HIGH", 60, u[:2] + t[:3],
                   "Time pressure is linked to a threatened loss, restriction, legal consequence, or instruction to avoid independent verification.")


# 5. Malware / suspicious-link delivery


def detect_malware_delivery(text: str) -> List[RuleMatch]:
    s = _norm(text)

    short_url = [
        r"\b(?:bit\.ly|tinyurl\.com|t\.co|cutt\.ly|is\.gd)/[^\s<>()]+"
    ]

    risky_file = [
        r"\b[\w.-]+\.(?:exe|scr|bat|cmd|js|vbs|ps1|msi|apk)\b"
    ]

    attached_executable = [
        r"\battached\s+(?:executable|program|application|installer|file)\b",
        r"\b(?:executable|installer)\s+attachment\b"
    ]

    download = [
        r"\b(?:download|install|open|run|execute|launch)\b"
    ]

    execution = [
        r"\b(?:run|execute|launch|install|open)\b"
    ]

    remote = [
        r"\b(?:remote access|remote assistance|screen sharing|anydesk|teamviewer|ultraviewer)\b"
    ]

    context = [
        r"\b(?:attached|attachment|file|installer|update|security patch|invoice|document|package)\b",
        r"\b(?:grant|allow|enable)\s+(?:access|permission|control)\b",
        r"\b(?:disable|turn off)\s+(?:antivirus|defender|security)\b",
        r"\b(?:run|execute|install)\s+(?:as administrator|this file)\b"
    ]

    su = _hits(short_url, s)
    rf = _hits(risky_file, s)
    ae = _hits(attached_executable, s)
    dl = _hits(download, s)
    ex = _hits(execution, s)
    ra = _hits(remote, s)
    cx = _hits(context, s)

    # Executable files require an execution-related instruction.
    file_delivery = bool(
        (rf or ae)
        and ex
        and _near(s, risky_file + attached_executable, execution, 160)
    )

    # A shortened URL requires a related delivery or access instruction.
    link_delivery = bool(
        su
        and (dl or ra)
        and _near(s, short_url, download + remote, 160)
    )

    # Remote-access tools require a related instruction or permission request.
    remote_delivery = bool(
        ra
        and (dl or cx)
        and _near(s, remote, download + context, 160)
    )

    if not (file_delivery or link_delivery or remote_delivery):
        return []

    evidence = rf[:2] + ae[:2] + dl[:2] + ra[:2] + su[:1] + cx[:2]

    return _result(
        "suspicious_malware_delivery",
        "malware_suspicious_link",
        "HIGH",
        70,
        evidence,
        "A suspicious file, shortened link, or remote-access tool appears "
        "with a related delivery or execution instruction."
    )


# 6. Text obfuscation: supporting signal, not an attack category by itself

def detect_obfuscation(text: str) -> List[RuleMatch]:
    if not isinstance(text, str) or not text:
        return []
    hidden = re.findall(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", text)
    disguised_patterns = [r"\bp@ssword\b", r"\bpa55word\b", r"\bpassw0rd\b",
                          r"\b0tp\b", r"\bp1n\b", r"\bv3rify\b", r"\bver1fy\b", r"\bacc0unt\b"]
    disguised = _hits(disguised_patterns, text.lower())
    if not hidden and not disguised:
        return []
    evidence = ([f"{len(hidden)} hidden/invisible Unicode character(s)"] if hidden else []) + disguised[:5]
    return _result("text_obfuscation", "supporting_signal", "LOW", 15, evidence,
                   "The text contains hidden Unicode or disguised terms. This may evade filters, but does not prove malicious intent.")


# 7. Subtle psychological manipulation

def detect_subtle_manipulation(text: str) -> List[RuleMatch]:
    s = _norm(text)
    groups = {
        "secrecy": [r"\bdon't tell anyone\b", r"\bdo not tell anyone\b",
                    r"\bkeep this (?:between us|confidential|secret)\b", r"\bbetween you and me\b",
                    r"\bkeep this to yourself\b"],
        "trust manipulation": [r"\bi trust only you\b", r"\byou are the only (?:person|one)\b",
                               r"\bi can rely only on you\b", r"\byou are special\b",
                               r"\bi know i can trust you\b"],
        "verification avoidance": [r"\bno need to verify\b", r"\bdon't contact anyone else\b",
                                   r"\bdo not contact anyone else\b", r"\bskip the usual verification\b",
                                   r"\bdon't ask anyone\b", r"\bdo not involve (?:anyone|the team)\b"]}
    found = [name + ": " + ", ".join(_hits(patterns, s)[:2])
             for name, patterns in groups.items() if _hits(patterns, s)]
    if len(found) < 2:
        return []
    return _result("subtle_psychological_manipulation", "supporting_signal", "LOW", 15, found,
                   "Multiple manipulation indicators occur together. They are supporting evidence only.")


# 8. Trust language mixed with risky action

def detect_mixed_signals(text: str) -> List[RuleMatch]:
    s = _norm(text)
    trust = [r"\byou can trust me\b", r"\btrust me\b", r"\bfor your safety\b",
             r"\bthis is completely safe\b", r"\bi assure you\b", r"\bno need to worry\b",
             r"\bi am here to help\b"]
    action = [r"\b(?:send|transfer|pay|deposit)\b",
              r"\b(?:share|provide|submit)\s+(?:your\s+)?(?:password|otp|pin|credentials)\b",
              r"\b(?:install|download)\b", r"\bnew\s+(?:bank\s+)?account\b",
              r"\b(?:click|open)\s+(?:this\s+)?link\b"]
    t, a = _hits(trust, s), _hits(action, s)
    if not t or not a or not _near(s, trust, action, 180):
        return []
    return _result("trust_based_mixed_signal", "supporting_signal", "LOW", 15, t[:2] + a[:2],
                   "Reassurance language appears near a potentially risky requested action. This is supporting evidence, not proof of fraud.")


# 9. Main engine

def run_rule_engine(text: str) -> RuleEngineResult:
    """Run all rules and aggregate heuristic scores."""
    if not isinstance(text, str):
        text = ""
    detectors = [detect_credential_theft, detect_financial_scam,
                 detect_authority_impersonation, detect_urgency_manipulation,
                 detect_malware_delivery, detect_obfuscation,
                 detect_subtle_manipulation, detect_mixed_signals]
    matches: List[RuleMatch] = []
    for detector in detectors:
        matches.extend(detector(text))

    category_scores: Dict[str, int] = {}
    supporting_score = 0
    for match in matches:
        if match.category == "supporting_signal":
            supporting_score += match.score
        else:
            category_scores[match.category] = min(100, category_scores.get(match.category, 0) + match.score)

    detected_categories = list(category_scores)
    threat_score = min(100, sum(category_scores.values()) + min(supporting_score, 20))
    if threat_score >= 70:
        risk = "CRITICAL"
    elif threat_score >= 50:
        risk = "HIGH"
    elif threat_score >= 25:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    if matches:
        summary = (f"Detected {len(matches)} rule match(es) across {len(detected_categories)} "
                   f"attack categor(y/ies), with {supporting_score} supporting-signal points. "
                   "Rule score is heuristic, not a probability.")
    else:
        summary = "No suspicious rule patterns detected."
    return RuleEngineResult(matches, category_scores, threat_score, risk, detected_categories, summary)
