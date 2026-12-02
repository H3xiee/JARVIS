from narrative.personality_engine import (
    ConversationKind, JarvisResponse, PersonalityEngine, ResponseMode,
)


def test_conversation_categories_distinguish_chat_from_actions():
    engine = PersonalityEngine()
    assert engine.classify("Good morning, JARVIS.").kind is ConversationKind.GREETING
    assert engine.classify("I'm tired of debugging this.").kind is ConversationKind.FRUSTRATION
    assert engine.classify("I wonder how this works.").kind is ConversationKind.THINKING_ALOUD
    assert engine.classify("I wonder whether I should open my project.").kind is ConversationKind.THINKING_ALOUD
    assert engine.classify("What tools do you currently have?").kind is ConversationKind.CAPABILITY
    assert engine.classify("Explain this Python error.").kind is ConversationKind.TECHNICAL
    assert engine.classify("Why did the last task fail?").kind is ConversationKind.DIAGNOSTIC
    assert engine.classify("And what about the second option?").kind is ConversationKind.FOLLOW_UP
    assert engine.classify("Thanks, that's all.").kind is ConversationKind.CONVERSATION_CLOSURE
    action = engine.classify("Open my project.")
    assert action.kind is ConversationKind.ACTION and action.explicit_action


def test_explicit_help_request_is_not_misread_as_frustration():
    assessment = PersonalityEngine().classify("I'm tired of debugging this. Can you help me?")
    assert assessment.kind is ConversationKind.ACTION
    assert not assessment.conversational_only


def test_policy_is_turn_specific_and_does_not_authorize_tools():
    engine = PersonalityEngine()
    assessment = engine.classify("I'm tired of debugging this.")
    policy = engine.policy_text(assessment)
    assert "frustration" in policy.lower()
    assert "Do not start debugging unless the user asks" in policy


def test_background_observation_can_be_silent_and_response_is_structured():
    assessment = PersonalityEngine().classify("The room is quiet.", background=True)
    assert assessment.kind is ConversationKind.BACKGROUND
    assert "Do not interrupt" in PersonalityEngine().policy_text(assessment)
    response = JarvisResponse("", should_speak=False, priority="low").to_dict()
    assert response["text"] == "" and response["should_speak"] is False


def test_ambiguous_messages_do_not_dispatch_actions_from_mentions():
    engine = PersonalityEngine()
    for text, expected in (
        ("I wonder why this happens.", ConversationKind.THINKING_ALOUD),
        ("I'm tired of debugging this.", ConversationKind.FRUSTRATION),
        ("Can you explain what this function does?", ConversationKind.TECHNICAL),
        ("Interesting. Tell me more.", ConversationKind.FOLLOW_UP),
        ("That wasn't what I asked.", ConversationKind.CORRECTION),
        ("Stop speaking for a moment.", ConversationKind.SPEECH_CONTROL),
    ):
        assessment = engine.classify(text)
        assert assessment.kind is expected, (text, assessment)
        assert not assessment.may_dispatch_action, (text, assessment)


def test_follow_up_uses_recent_conversation_context():
    engine = PersonalityEngine()
    context = {"history": [
        {"role": "user", "content": "Can you explain this function?"},
        {"role": "jarvis", "content": "It validates the input before saving."},
    ]}
    assessment = engine.classify("That one.", context=context)
    assert assessment.kind is ConversationKind.FOLLOW_UP
    assert engine.classify("That one.").kind is ConversationKind.CASUAL


def test_action_mention_in_question_or_thinking_aloud_never_dispatches():
    engine = PersonalityEngine()
    for text in ("I wonder whether I should open my project.",
                 "Why would you open the project automatically?",
                 "Could you explain how opening a project works?",
                 "I wonder whether to fly to Tokyo.",
                 "Why would you investigate that?"):
        assessment = engine.classify(text)
        assert not assessment.may_dispatch_action, (text, assessment)


def test_desktop_navigation_and_osint_imperatives_remain_actions():
    engine = PersonalityEngine()
    for text in ("Fly to Tokyo.", "Investigate torvalds.", "Mute the volume."):
        assessment = engine.classify(text)
        assert assessment.may_dispatch_action, (text, assessment)


def test_provider_style_policy_is_shared_for_agent_and_chat_prompts():
    policy = PersonalityEngine().shared_style_text()
    assert "composed" in policy.lower()
    assert "avoid formulaic acknowledgements" in policy.lower()


def test_conversation_closure_is_brief_and_does_not_invite_more_requests():
    engine = PersonalityEngine()
    assessment = engine.classify("Thanks, that's all.")
    assert assessment.should_respond
    assert not assessment.may_dispatch_action
    assert "do not invite another request" in engine.policy_text(assessment).lower()


def test_profile_settings_shape_prompts_and_disable_humour_for_technical_or_serious_turns():
    engine = PersonalityEngine({"profile": {
        "confidence": 0.95, "formality": 0.2, "warmth": 0.7,
        "humour_intensity": 0.9, "conversational_naturalness": 0.9,
        "verbosity": 0.8, "initiative": 0.2,
        "emotional_sensitivity": 0.9, "conversational_restraint": 0.9,
    }})
    technical = engine.policy_text(engine.classify("Explain DNS caching."), context={"current_text": "Explain DNS caching."})
    serious = engine.policy_text(engine.classify("I lost my job this morning."))
    requested_humour = engine.policy_text(
        engine.classify("Tell me a gentle joke."), context={"current_text": "Tell me a gentle joke."}
    )
    assert "decisive when evidence supports it" in technical
    assert "detailed when useful" in technical
    assert "humour off" in technical.lower()
    assert "humour off" in serious.lower()
    assert "humour light and requested" in requested_humour.lower()


def test_repetition_guard_removes_only_a_repeated_acknowledgement():
    engine = PersonalityEngine()
    assessment = engine.classify("What does the service return?")
    history = {"history": [{"role": "jarvis", "content": "I see. It returns a status."}],
               "current_text": "What does the service return?"}
    result = engine.validate_response("I see. It returns a list.", assessment, context=history)
    assert result.text == "It returns a list."
    assert result.issues == ("repeated_acknowledgement_removed",)
    assert engine.validate_response("I see.", assessment, context=history).text == "I see."


def test_response_stream_guard_preserves_sentence_while_dropping_repeated_opening():
    engine = PersonalityEngine()
    chunks = []
    assessment = engine.classify("What does the service return?")
    guard = engine.stream_guard(
        chunks.append, assessment,
        context={"current_text": "What does the service return?",
                 "history": [{"role": "jarvis", "content": "I see. Earlier answer."}]},
    )
    guard.push("I see.")
    assert chunks == []
    guard.push(" The endpoint returns JSON.")
    guard.finish()
    assert "".join(chunks).strip() == "The endpoint returns JSON."


def test_declined_offer_guard_removes_unrelated_follow_up_invitation():
    engine = PersonalityEngine()
    user_text = "No quiet environment needed, thanks; the tea will do. What is one small silver lining on a day like that?"
    assessment = engine.classify(user_text)
    result = engine.validate_response(
        "A quiet evening with a warm cup of tea is a small silver lining in itself. "
        "Would you like me to pull up calming playlists?",
        assessment,
        context={"current_text": user_text},
    )
    assert result.text == "A quiet evening with a warm cup of tea is a small silver lining in itself."
    assert "unsolicited_invitation_after_decline_removed" in result.issues


def test_declined_offer_guard_suppresses_invitation_before_streaming_to_tts():
    engine = PersonalityEngine()
    user_text = "No quiet environment needed, thanks; the tea will do. What is one small silver lining on a day like that?"
    assessment = engine.classify(user_text)
    chunks = []
    guard = engine.stream_guard(
        chunks.append, assessment, context={"current_text": user_text},
    )
    guard.push("A quiet evening with tea is a small silver lining. ")
    guard.push("Would you like calming playlists?")
    guard.finish()
    streamed = "".join(chunks)
    assert streamed == "A quiet evening with tea is a small silver lining. "
    assert "Would you like" not in streamed


def test_response_modes_keep_silence_separate_from_authorized_notifications():
    engine = PersonalityEngine()
    silent = engine.classify("The room is quiet.", background=True)
    interrupted = engine.classify("Stop talking.")
    assert silent.response_mode is ResponseMode.NO_RESPONSE and not silent.should_respond
    assert interrupted.response_mode is ResponseMode.USER_INTERRUPTION and not interrupted.should_respond
    notification = engine.response_metadata(silent, source="configured_notification", priority="critical")
    assert notification.response_mode == ResponseMode.CONFIGURED_NOTIFICATION.value
    assert notification.should_speak and notification.priority == "critical"


def test_content_review_request_does_not_become_supervisor_action():
    assessment = PersonalityEngine().classify("Could you check this sentence for clarity?")
    assert assessment.kind is ConversationKind.TECHNICAL
    assert not assessment.may_dispatch_action

