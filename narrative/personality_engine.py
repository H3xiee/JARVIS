"""Conversation classification and response policy for the JARVIS chat path.

The classifier is deliberately lightweight and deterministic. It describes a
turn; it does not authorize tools or replace the Supervisor's routing rules.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Optional


class ConversationKind(str, Enum):
    GREETING = "greeting"
    CASUAL = "casual"
    THINKING_ALOUD = "thinking_aloud"
    QUESTION = "question"
    CAPABILITY = "capability"
    TECHNICAL = "technical"
    ACTION = "action"
    COMPLEX_TASK = "complex_task"
    DIAGNOSTIC = "diagnostic"
    FOLLOW_UP = "follow_up"
    FRUSTRATION = "frustration"
    CORRECTION = "correction"
    TOPIC_SWITCH = "topic_switch"
    CONVERSATION_CLOSURE = "conversation_closure"
    APPRECIATION = "appreciation"
    SERIOUS = "serious"
    SPEECH_CONTROL = "speech_control"
    BACKGROUND = "background_observation"


class ResponseMode(str, Enum):
    NO_RESPONSE = "no_response"
    BRIEF_ACKNOWLEDGEMENT = "brief_acknowledgement"
    FULL_RESPONSE = "full_response"
    USER_INTERRUPTION = "user_interruption"
    CONFIGURED_NOTIFICATION = "configured_notification"


@dataclass(frozen=True)
class ConversationAssessment:
    kind: ConversationKind
    confidence: float
    explicit_action: bool = False
    emotion: str = "neutral"

    @property
    def response_mode(self) -> ResponseMode:
        if self.kind is ConversationKind.SPEECH_CONTROL:
            return ResponseMode.USER_INTERRUPTION
        if self.kind is ConversationKind.BACKGROUND:
            return ResponseMode.NO_RESPONSE
        if self.kind in {ConversationKind.GREETING, ConversationKind.CASUAL,
                         ConversationKind.APPRECIATION, ConversationKind.CONVERSATION_CLOSURE}:
            return ResponseMode.BRIEF_ACKNOWLEDGEMENT
        return ResponseMode.FULL_RESPONSE

    @property
    def conversational_only(self) -> bool:
        return self.kind in {
            ConversationKind.GREETING,
            ConversationKind.CASUAL,
            ConversationKind.THINKING_ALOUD,
            ConversationKind.FRUSTRATION,
            ConversationKind.CORRECTION,
            ConversationKind.TOPIC_SWITCH,
            ConversationKind.CONVERSATION_CLOSURE,
            ConversationKind.APPRECIATION,
            ConversationKind.SERIOUS,
            ConversationKind.BACKGROUND,
            ConversationKind.SPEECH_CONTROL,
        }

    @property
    def should_respond(self) -> bool:
        return self.response_mode not in {ResponseMode.NO_RESPONSE, ResponseMode.USER_INTERRUPTION}

    @property
    def may_dispatch_action(self) -> bool:
        """Only a classified explicit request may be offered to Supervisor."""
        return self.explicit_action and self.kind is ConversationKind.ACTION


@dataclass(frozen=True)
class JarvisResponse:
    """User-facing answer plus delivery metadata; actions remain Supervisor-owned."""

    text: str
    emotion: str = "neutral"
    delivery: str = "calm"
    priority: str = "normal"
    should_speak: bool = True
    action: Optional[dict] = None
    error: Optional[str] = None
    kind: str = "casual"
    response_mode: str = "full_response"
    acknowledgement: bool = False
    source: str = "conversation"

    def to_dict(self) -> dict:
        return asdict(self)


_ACTION_VERBS = (
    r"open|launch|close|switch|enable|disable|turn on|turn off|search (?:the )?(?:web|online|internet)|"
    r"search for|look up|find(?: my)?|check(?: my)?|show|read|summari[sz]e|create|write|edit|save|move|copy|"
    r"delete|remove|send|reply|forward|book|schedule|set a reminder|run|execute|install|debug|fix|help|cancel|stop|undo|"
    r"fly|glide|navigate|zoom|investigate|stalk|track|mute|unmute|reset"
)
_DIRECT_ACTION_RE = re.compile(rf"^(?:(?:please|hey jarvis|jarvis)\s+)*(?:{_ACTION_VERBS})\b", re.I)
_REQUEST_ACTION_RE = re.compile(
    rf"(?:^|[.!?;,]\s+)(?:please|can you|could you|would you|will you|i need you to|i want you to|help me)\b"
    rf"\s+(?:please\s+)?(?:{_ACTION_VERBS})\b",
    re.I,
)
_QUOTED_SPAN_RE = re.compile(r"(?<!\w)(['\"“‘])(.+?)(?:\1|[”’])", re.S)
_GREETING_RE = re.compile(r"^(?:hi|hello|hey|good morning|good afternoon|good evening|morning|evening|hiya)(?:\s+jarvis)?[.!?]*$", re.I)
_FRUSTRATION_RE = re.compile(r"\b(?:tired of|sick of|fed up|frustrat(?:ed|ing)|annoy(?:ed|ing)|this is a pain|can't stand|this (?:isn't|is not) working|this keeps failing|stuck again|not acceptable)\b", re.I)
_THINKING_RE = re.compile(r"\b(?:(?:perhaps|maybe)\s+)?(?:i (?:wonder|think|guess|suppose|should|need to|ought to|could|might)|just thinking aloud|i was wondering|it makes me wonder|overthinking everything)\b", re.I)
_CORRECTION_RE = re.compile(
    r"\b(?:that wasn't what i asked|that's not what i asked|not what i meant|you misunderstood|i meant|let me rephrase|"
    r"you(?:'re| are) explaining too much|you(?:'re| are) not understanding|we(?:'ve| have) already tried that|"
    r"that doesn't answer my question|you already said that|no,? use the other)\b", re.I
)
_TOPIC_SWITCH_RE = re.compile(r"\b(?:let's|let us) (?:leave|drop|park) (?:that|this|the topic) for now\b", re.I)
_CLOSURE_RE = re.compile(
    r"^(?:thanks?(?:,?\s+(?:that(?:'s| is) all|that's enough|we're done))?|"
    r"that(?:'s| is) all(?:\s+for now)?|we can stop here|goodbye|bye(?: for now)?)[.! ]*$",
    re.I,
)
_STOP_SPEECH_RE = re.compile(r"^(?:please\s+)?(?:(?:stop|pause|cancel|interrupt)\s+(?:speaking|talking|the speech|your voice)|be quiet)(?:\s+(?:for a moment|for now|please))?[.! ]*$", re.I)
_DIAGNOSTIC_RE = re.compile(r"\b(?:why did (?:that|the last task|it) fail|what went wrong|diagnos(?:e|is)|explain this error|error report)\b", re.I)
_CAPABILITY_RE = re.compile(r"\b(?:what can you do|what tools do you|your capabilities)\b", re.I)
_TECH_RE = re.compile(
    r"\b(?:python|javascript|typescript|code|debug|error|stack trace|architecture|algorithm|database|api|compiler|function|class|test suite|dns|sql|http|git|deployment|network|server|cache|"
    r"ai agent|agent|chatbot|llm|hallucinat(?:e|es|ion)|neural networks?|rag|persistent memory|memory architecture|event[- ]driven)\b", re.I
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:tell me more|go on|continue|what about|which one|what then|give me an example|what should i build first|"
    r"let's approach this differently)\b|^(?:and|but|why|how)\b", re.I
)
_ANAPHORA_RE = re.compile(r"\b(?:it|its|the other one|the first one|the second one|same|those|what's its|what are its)\b|^(?:that|this)\b", re.I)
_POSITIVE_ACK_RE = re.compile(r"\bthat's (?:actually )?(?:a good idea|great|helpful)\b", re.I)
_INTERNAL_TASK_RE = re.compile(r"\b(?:this|that|the|my)\s+(?:sentence|phrase|paragraph|wording|grammar|code|function|answer|explanation)\b", re.I)
_APPRECIATION_RE = re.compile(r"^(?:thanks?(?: so much)?(?: for .+)?|thank you(?: so much)?(?: for .+)?|i appreciate (?:that|it|your help)|much appreciated)[.! ]*$", re.I)
_COMPLEX_REQUEST_RE = re.compile(r"^(?:please\s+)?(?:plan|design|compare|outline|walk me through|help me (?:plan|design|compare|organise|organize)|(?:write|draft|compose|create) (?:a |an |the )?(?:(?:short|brief|concise|clear) )?(?:explanation|summary|example|plan|outline|paragraph|message|reply))\b", re.I)
_SERIOUS_RE = re.compile(r"\b(?:someone (?:is|might be) hurt|i lost my job|loss of a loved one|medical emergency|data breach|security incident|deployment is down|i(?:'m| am) (?:worried|concerned))\b", re.I)
_ACK_PREFIX_RE = re.compile(r"^(?P<ack>(?:i see|i understand|understood|certainly|of course|absolutely|right|sure|that makes sense|good question|thank you|thanks))(?P<punct>[,.!]?)\s+", re.I)
_DECLINED_OFFER_RE = re.compile(
    r"\b(?:no\b[^.!?]{0,80}\b(?:thanks?|needed|required|necessary)|"
    r"(?:that's|that is|the tea|this) (?:all )?i need|"
    r"(?:that|this|the tea) will do|i'm good|i am good|not interested)\b", re.I,
)
_INVITATION_SENTENCE_RE = re.compile(
    r"\b(?:would you like|do you want|shall i|may i|want me to|"
    r"can i (?:also )?|if you'd like|if you would like)\b", re.I,
)


def _outside_quotes(text: str) -> str:
    """Remove quoted examples before checking whether a command was requested."""
    return _QUOTED_SPAN_RE.sub(" ", str(text or ""))


@dataclass(frozen=True)
class PersonalityProfile:
    """Provider-independent behavioural settings; each value is on a 0–1 scale."""

    confidence: float = 0.78
    formality: float = 0.42
    warmth: float = 0.58
    humour_intensity: float = 0.22
    conversational_naturalness: float = 0.88
    verbosity: float = 0.42
    initiative: float = 0.34
    emotional_sensitivity: float = 0.76
    conversational_restraint: float = 0.82

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, Any]]) -> "PersonalityProfile":
        defaults = cls()
        if not isinstance(value, Mapping):
            return defaults
        parsed = {}
        for name in cls.__dataclass_fields__:
            raw = value.get(name, getattr(defaults, name))
            try:
                parsed[name] = max(0.0, min(1.0, float(raw)))
            except (TypeError, ValueError):
                parsed[name] = getattr(defaults, name)
        if "humour_intensity" not in value and isinstance(value.get("humour"), str):
            parsed["humour_intensity"] = {
                "off": 0.0, "none": 0.0, "dry_subtle_occasional": defaults.humour_intensity,
                "occasional restrained wit": defaults.humour_intensity,
            }.get(value["humour"].lower(), defaults.humour_intensity)
        return cls(**parsed)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ResponseValidation:
    text: str
    issues: tuple[str, ...] = ()
    response_mode: ResponseMode = ResponseMode.FULL_RESPONSE


class PersonalityEngine:
    """Classify user turns and render a single configurable policy block."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None):
        self.config = dict(config or {})
        profile_value = self.config.get("profile", self.config)
        self.profile = PersonalityProfile.from_mapping(profile_value)

    @classmethod
    def from_project_config(cls) -> "PersonalityEngine":
        try:
            from core.config import get_config
            value = get_config("personality", {})
            return cls(value if isinstance(value, dict) else {})
        except Exception:
            return cls()

    def classify(self, text: str, *, context: Optional[Mapping[str, Any]] = None,
                 background: bool = False) -> ConversationAssessment:
        value = (text or "").strip()
        if background:
            return ConversationAssessment(ConversationKind.BACKGROUND, 0.98)
        if not value:
            return ConversationAssessment(ConversationKind.BACKGROUND, 1.0)
        if _STOP_SPEECH_RE.match(value):
            return ConversationAssessment(ConversationKind.SPEECH_CONTROL, 0.99)
        if _TOPIC_SWITCH_RE.search(value):
            return ConversationAssessment(ConversationKind.TOPIC_SWITCH, 0.9)
        if _CLOSURE_RE.match(value):
            return ConversationAssessment(ConversationKind.CONVERSATION_CLOSURE, 0.94)
        if _APPRECIATION_RE.match(value):
            return ConversationAssessment(ConversationKind.APPRECIATION, 0.94, emotion="positive")
        if _SERIOUS_RE.search(value):
            return ConversationAssessment(ConversationKind.SERIOUS, 0.9, emotion="concerned")
        if _CAPABILITY_RE.search(value):
            return ConversationAssessment(ConversationKind.CAPABILITY, 0.9)
        history = self._usable_history(context, value)
        has_prior_turn = bool(history)
        prior_text = " ".join(str(item.get("content", "")) for item in history).lower()
        if has_prior_turn and re.match(r"^(?:can|could|would) you do that\b", value, re.I):
            choices = set(re.findall(r"\b(?:archive|delete|remove|open|close|send|move|copy|keep|restore)\b", prior_text))
            if len(choices) > 1 or re.search(r"\beither\b.+\bor\b", prior_text, re.S):
                return ConversationAssessment(ConversationKind.QUESTION, 0.45)
        # Interrogatives that contain an action verb are requests for an
        # explanation, not instructions to perform that action.
        if re.match(r"^(?:why|how|what|when|where|who)\b", value, re.I):
            if _DIAGNOSTIC_RE.search(value):
                return ConversationAssessment(ConversationKind.DIAGNOSTIC, 0.9)
            if has_prior_turn and (_FOLLOWUP_RE.search(value) or _ANAPHORA_RE.search(value)):
                return ConversationAssessment(ConversationKind.FOLLOW_UP, 0.86)
            if _TECH_RE.search(value):
                return ConversationAssessment(ConversationKind.TECHNICAL, 0.78)
            return ConversationAssessment(ConversationKind.QUESTION, 0.75)
        unquoted = _outside_quotes(value).strip()
        if _COMPLEX_REQUEST_RE.match(unquoted):
            return ConversationAssessment(ConversationKind.COMPLEX_TASK, 0.86)
        if _DIRECT_ACTION_RE.search(unquoted) or _REQUEST_ACTION_RE.search(unquoted):
            if _INTERNAL_TASK_RE.search(unquoted):
                return ConversationAssessment(ConversationKind.TECHNICAL, 0.82)
            return ConversationAssessment(ConversationKind.ACTION, 0.9, explicit_action=True)
        if _CORRECTION_RE.search(value):
            return ConversationAssessment(ConversationKind.CORRECTION, 0.92, emotion="disappointed")
        if _FRUSTRATION_RE.search(value):
            return ConversationAssessment(ConversationKind.FRUSTRATION, 0.88, emotion="frustrated")
        if _POSITIVE_ACK_RE.search(value):
            return ConversationAssessment(ConversationKind.CASUAL, 0.78, emotion="positive")
        greeting_text = re.sub(r"[,.!?]+", " ", value).strip()
        if _GREETING_RE.match(greeting_text):
            return ConversationAssessment(ConversationKind.GREETING, 0.98)
        if _THINKING_RE.search(value):
            return ConversationAssessment(ConversationKind.THINKING_ALOUD, 0.84)
        if _DIAGNOSTIC_RE.search(value):
            return ConversationAssessment(ConversationKind.DIAGNOSTIC, 0.9)
        if has_prior_turn and (_FOLLOWUP_RE.search(value) or _ANAPHORA_RE.search(value)):
            return ConversationAssessment(ConversationKind.FOLLOW_UP, 0.86)
        if _FOLLOWUP_RE.search(value):
            return ConversationAssessment(ConversationKind.FOLLOW_UP, 0.65)
        if _TECH_RE.search(value):
            return ConversationAssessment(ConversationKind.TECHNICAL, 0.78)
        if value.endswith("?") or re.match(r"^(?:who|what|when|where|why|how|is|are|do|does|did|can|could|would|should)\b", value, re.I):
            return ConversationAssessment(ConversationKind.QUESTION, 0.75)
        return ConversationAssessment(ConversationKind.CASUAL, 0.58)

    @staticmethod
    def _usable_history(context: Optional[Mapping[str, Any]], current_text: str) -> list[dict]:
        if not context:
            return []
        raw = context.get("history", [])
        if not isinstance(raw, (list, tuple)):
            return []
        history = [dict(item) for item in raw if isinstance(item, Mapping)]
        # The desktop records the current user turn before routing it.
        if history and history[-1].get("role") == "user" and str(history[-1].get("content", "")).strip() == current_text:
            history.pop()
        return history[-8:]

    def policy_text(self, assessment: ConversationAssessment, *, context: Optional[Mapping[str, Any]] = None) -> str:
        """Return consistent provider-independent behavioural guidance; never grants tools."""
        if self.profile.verbosity < 0.25:
            length = "very concise unless the user explicitly requests depth"
        elif self.profile.verbosity < 0.48:
            length = "concise; answer directly and stop when complete"
        elif self.profile.verbosity < 0.72:
            length = "balanced; add context only when it helps answer the request"
        else:
            length = "detailed when useful, while avoiding repetition and padding"
        if assessment.kind in {ConversationKind.GREETING, ConversationKind.CASUAL,
                               ConversationKind.APPRECIATION, ConversationKind.CONVERSATION_CLOSURE}:
            length = "brief and conversational"
        elif assessment.kind in {ConversationKind.TECHNICAL, ConversationKind.DIAGNOSTIC, ConversationKind.COMPLEX_TASK}:
            if self.profile.verbosity < 0.25:
                length = "compact and precise; include only the detail needed to answer"
            elif self.profile.verbosity >= 0.72:
                length = "detailed when useful, with clear structure and no padding"
            else:
                length = "as detailed as the question needs; structure complex explanations clearly"
        elif assessment.kind is ConversationKind.CORRECTION:
            length = "short enough to show the correction was heard; then answer the corrected request"
        cues = {
            ConversationKind.FRUSTRATION: "Acknowledge the difficulty without a stock empathy phrase. Check recent attempts and do not repeat failed suggestions. Do not start debugging unless the user asks for help.",
            ConversationKind.CORRECTION: "Briefly acknowledge the miss, adapt to the correction, and do not defend or repeat the earlier answer.",
            ConversationKind.TOPIC_SWITCH: "Acknowledge the change and stop pursuing the previous topic unless asked to resume it.",
            ConversationKind.CONVERSATION_CLOSURE: "Close in one short line. Do not invite another request or add a new topic.",
            ConversationKind.APPRECIATION: "Accept thanks naturally and briefly; do not turn it into a new exchange.",
            ConversationKind.SERIOUS: "Respond with measured care. Do not use humour, minimise the concern, or invent emotional certainty.",
            ConversationKind.SPEECH_CONTROL: "Stop speech immediately and do not produce a spoken acknowledgement.",
            ConversationKind.THINKING_ALOUD: "Treat this as an opening for conversation, not as permission to research or act. Do not diagnose or prescribe unless asked.",
            ConversationKind.FOLLOW_UP: "Resolve references from recent turns. Continue from an unfinished answer when the stopping point is visible; do not restart the explanation.",
            ConversationKind.GREETING: "Reply naturally and briefly; avoid a capability list.",
            ConversationKind.BACKGROUND: "Do not interrupt unless there is a useful, time-sensitive reason.",
            ConversationKind.ACTION: "The user requested an action. Follow the existing Supervisor, trust, and confirmation boundaries.",
            ConversationKind.COMPLEX_TASK: "Complete the requested thinking or writing task directly. Use useful structure, and do not dispatch an external tool unless a separate explicit system action is required.",
            ConversationKind.TECHNICAL: "Be precise and explain enough to answer the technical question.",
            ConversationKind.DIAGNOSTIC: "Use available evidence and distinguish confirmed causes from possibilities.",
        }.get(assessment.kind, "Answer the current turn directly; ask one concise clarifying question only when needed.")
        humour = self.profile.humour_intensity
        current_text = str((context or {}).get("current_text", ""))
        humour_requested = bool(re.search(r"\b(?:tell|give) me (?:a )?(?:gentle )?(?:joke|witty|funny)\b", current_text, re.I))
        if assessment.kind in {
            ConversationKind.FRUSTRATION, ConversationKind.CORRECTION, ConversationKind.SERIOUS,
            ConversationKind.TECHNICAL, ConversationKind.DIAGNOSTIC, ConversationKind.ACTION,
            ConversationKind.COMPLEX_TASK,
        }:
            humour = 0.0
            humour_text = "off"
        elif humour_requested:
            humour = max(humour, 0.35)
            humour_text = "light and requested"
        else:
            humour_text = "off" if humour < 0.08 else (
                "rare and understated" if humour < 0.32 else "light and situational" if humour < 0.62 else "noticeable but never forced"
            )
        mode_guidance = {
            ResponseMode.NO_RESPONSE: "No response is required; remain silent.",
            ResponseMode.USER_INTERRUPTION: "Cancel current speech immediately; do not acknowledge aloud.",
            ResponseMode.BRIEF_ACKNOWLEDGEMENT: "A brief acknowledgement is sufficient; avoid adding an invitation.",
            ResponseMode.FULL_RESPONSE: "Answer the request fully enough to be useful.",
            ResponseMode.CONFIGURED_NOTIFICATION: "Speak only when the caller has explicitly authorized this notification; preserve critical confirmation and safety feedback.",
        }[assessment.response_mode]
        history = self._usable_history(context, str((context or {}).get("current_text", "")))
        repeated_openings = self.recent_acknowledgements(history)
        repeat_guidance = (
            "Recent assistant openings to avoid: " + ", ".join(repr(x) for x in repeated_openings) + "."
            if repeated_openings else "Prefer a direct answer; add an acknowledgement only when it carries meaning."
        )
        return (
            "[CONVERSATION POLICY]\n"
            f"Turn type: {assessment.kind.value}. Response mode: {assessment.response_mode.value}. Desired length: {length}.\n"
            f"Guidance: {cues} {mode_guidance}\n"
            f"{self.profile_text(humour=humour_text)} {repeat_guidance}\n"
            f"{self.shared_style_text(self.profile)}"
        )

    def profile_text(self, *, humour: Optional[str] = None) -> str:
        p = self.profile
        confidence = "tentative where evidence is limited" if p.confidence < 0.4 else "calmly confident" if p.confidence < 0.82 else "decisive when evidence supports it"
        formality = "relaxed and conversational" if p.formality < 0.35 else "polished and approachable" if p.formality < 0.75 else "formal and restrained"
        warmth = "neutral and respectful" if p.warmth < 0.35 else "warm without overfamiliarity" if p.warmth < 0.75 else "distinctly warm"
        naturalness = "natural sentence rhythms; avoid templated openings" if p.conversational_naturalness >= 0.55 else "measured, plain phrasing"
        initiative = "offer a next step only when it clearly helps" if p.initiative < 0.55 else "suggest a useful next step when the user would benefit"
        sensitivity = "attend carefully to emotional cues and lower intensity when needed" if p.emotional_sensitivity >= 0.55 else "keep emotional language restrained"
        restraint = "avoid unsolicited advice, tool use, and follow-up questions" if p.conversational_restraint >= 0.6 else "use initiative when it adds clear value"
        humour = humour or ("off" if p.humour_intensity < 0.08 else "rare and understated")
        return (
            f"Behavioural profile: {confidence}; {formality}; {warmth}; British English without theatrical imitation; "
            f"{naturalness}; humour {humour}; {initiative}; {sensitivity}; {restraint}."
        )

    @staticmethod
    def recent_acknowledgements(history: list[dict], limit: int = 4) -> list[str]:
        found = []
        for item in reversed(history):
            if str(item.get("role", "")).lower() not in {"assistant", "jarvis", "ai"}:
                continue
            match = _ACK_PREFIX_RE.match(str(item.get("content", "")).strip())
            if match:
                phrase = match.group("ack").strip()
                if phrase.lower() not in {entry.lower() for entry in found}:
                    found.append(phrase)
            if len(found) >= limit:
                break
        return list(reversed(found))

    def validate_response(self, text: str, assessment: ConversationAssessment, *,
                          context: Optional[Mapping[str, Any]] = None) -> ResponseValidation:
        """Apply a narrow, language-neutral repetition guard and report other style concerns."""
        value = str(text or "").strip()
        issues: list[str] = []
        history = self._usable_history(context, str((context or {}).get("current_text", "")))
        match = _ACK_PREFIX_RE.match(value)
        recent = {phrase.lower() for phrase in self.recent_acknowledgements(history)}
        if (self.profile.conversational_naturalness >= 0.5 and match
                and match.group("ack").lower() in recent):
            remainder = value[match.end():].lstrip(" ,.!—–-")
            if remainder:
                value = remainder[0].upper() + remainder[1:]
                issues.append("repeated_acknowledgement_removed")
        if self.user_declined_offer(context):
            sentences = re.split(r"(?<=[.!?])\s+", value)
            kept = [sentence for sentence in sentences if not _INVITATION_SENTENCE_RE.search(sentence)]
            if len(kept) != len(sentences):
                value = " ".join(kept).strip()
                issues.append("unsolicited_invitation_after_decline_removed")
        if assessment.kind is ConversationKind.CONVERSATION_CLOSURE and re.search(
            r"\b(?:anything else|what else|how may i help|let me know if)\b", value, re.I
        ):
            issues.append("closure_invitation_review")
        return ResponseValidation(value, tuple(issues), assessment.response_mode)

    @staticmethod
    def user_declined_offer(context: Optional[Mapping[str, Any]]) -> bool:
        """Recognise an explicit decline in the current user turn, conservatively."""
        return bool(_DECLINED_OFFER_RE.search(str((context or {}).get("current_text", ""))))

    def response_metadata(self, assessment: ConversationAssessment, *, text: str = "",
                          priority: str = "normal", source: str = "conversation") -> JarvisResponse:
        response_mode = (
            ResponseMode.CONFIGURED_NOTIFICATION
            if source == "configured_notification" else assessment.response_mode
        )
        return JarvisResponse(
            text=text,
            emotion=assessment.emotion,
            delivery=self.delivery_for(assessment),
            priority=priority,
            should_speak=True if response_mode is ResponseMode.CONFIGURED_NOTIFICATION else assessment.should_respond,
            kind=assessment.kind.value,
            response_mode=response_mode.value,
            acknowledgement=response_mode is ResponseMode.BRIEF_ACKNOWLEDGEMENT,
            source=source,
        )

    def stream_guard(self, callback: Optional[Callable[[str], Any]], assessment: ConversationAssessment,
                     *, context: Optional[Mapping[str, Any]] = None) -> "ResponseStreamGuard":
        return ResponseStreamGuard(self, callback, assessment, context=context)

    @staticmethod
    def delivery_for(assessment: ConversationAssessment, *, kind: Optional[str] = None) -> str:
        """Map meaning to stable delivery labels; providers decide which controls exist."""
        if kind in {"confirmation", "warning", "failure"}:
            return "firm" if kind != "failure" else "neutral"
        if assessment.kind in {ConversationKind.TECHNICAL, ConversationKind.DIAGNOSTIC, ConversationKind.COMPLEX_TASK}:
            return "precise"
        if assessment.kind in {ConversationKind.FRUSTRATION, ConversationKind.CORRECTION}:
            return "warm"
        if assessment.kind in {ConversationKind.GREETING, ConversationKind.CASUAL, ConversationKind.APPRECIATION}:
            return "warm"
        return "calm"

    @staticmethod
    def shared_style_text(profile: Optional[PersonalityProfile] = None) -> str:
        """Stable personality guidance for the chat and tool-loop LLM prompts."""
        profile = profile or PersonalityProfile()
        profile_settings = PersonalityEngine({"profile": profile.as_dict()}).profile_text()
        return (
            "JARVIS is an original, refined British-inspired assistant, not an imitation of an actor or character performance. "
            "Use the supplied behavioural profile consistently across providers. Speak with composed, calm confidence and "
            "polished, approachable language. Follow the turn-specific humour setting; suppress humour for distress, frustration, serious matters, "
            "warnings, confirmations, and precise technical help. Avoid formulaic acknowledgements, repeated openings, "
            "unrequested advice, and invitations after closure. Never claim human feelings. Preserve user intent and "
            "never treat style guidance as permission to use tools. " + profile_settings
        )


class ResponseStreamGuard:
    """Hold only the opening clause long enough to suppress a redundant acknowledgement."""

    def __init__(self, engine: PersonalityEngine, callback: Optional[Callable[[str], Any]],
                 assessment: ConversationAssessment, *, context: Optional[Mapping[str, Any]] = None):
        self.engine = engine
        self.callback = callback
        self.assessment = assessment
        self.context = dict(context or {})
        self.pending = ""
        self.released = False
        self.filter_declined_invitation = engine.user_declined_offer(self.context)

    def push(self, chunk: str) -> None:
        if not chunk or self.callback is None:
            return
        if self.filter_declined_invitation:
            self.pending += chunk
            # Keep complete sentences intact while suppressing unrelated offers
            # before they enter either the visible stream or the speech queue.
            while True:
                match = re.match(r"^(.*?[.!?](?:['\")\]]*))(\s+)", self.pending, re.S)
                if not match:
                    break
                result = self.engine.validate_response(
                    match.group(1), self.assessment, context=self.context,
                )
                if result.text:
                    self.callback(result.text + match.group(2))
                self.pending = self.pending[match.end():]
            return
        if self.released:
            self.callback(chunk)
            return
        self.pending += chunk
        ack_only = re.fullmatch(
            r"(?:i see|i understand|understood|certainly|of course|absolutely|right|sure|that makes sense|good question|thank you|thanks)[,.!?]?",
            self.pending.strip(), re.I,
        )
        if (not ack_only and (re.search(r"[.!?](?:['\")\]]*)\s|[.!?]$|\n", self.pending)
                              or len(self.pending) >= 220)):
            self._release()

    def _release(self) -> None:
        if self.released:
            return
        result = self.engine.validate_response(self.pending, self.assessment, context=self.context)
        if result.text and self.callback:
            self.callback(result.text + (" " if self.pending.endswith(" ") and not result.text.endswith(" ") else ""))
        self.pending = ""
        self.released = True

    def finish(self) -> None:
        if self.pending:
            if self.filter_declined_invitation:
                result = self.engine.validate_response(
                    self.pending, self.assessment, context=self.context,
                )
                if result.text and self.callback:
                    self.callback(result.text)
                self.pending = ""
            else:
                self._release()


_DEFAULT_ENGINE = None


def get_personality_engine() -> PersonalityEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = PersonalityEngine.from_project_config()
    return _DEFAULT_ENGINE

