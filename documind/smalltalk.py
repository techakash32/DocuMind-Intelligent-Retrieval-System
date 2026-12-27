"""Tiny rule-based small talk so greetings and thanks get a friendly reply instead of a document-evidence abstention.

Only whole-message matches count, so "hello, what are the growth engineer requirements" still goes to retrieval.
Anything that is a real question about knowledge or facts is never handled here: answers stay grounded in the documents."""
from __future__ import annotations

import re

_GREET = {"hi", "hello", "hey", "yo", "hola", "namaste", "hii", "heya", "sup", "hi there", "hello there", "hey there",
          "good morning", "good afternoon", "good evening", "good night", "gm", "greetings"}
_HOW = {"how are you", "how are you doing", "how r u", "how r you", "how do you do", "whats up", "what is up", "how is it going", "hows it going", "how are things", "how are u", "how u doing", "how you doing", "how are you today", "hows life", "how have you been", "wassup", "whats new"}
_THANKS = {"thanks", "thank you", "thx", "ty", "thanks a lot", "thank you so much", "many thanks", "cheers", "great thanks", "ok thanks", "okay thanks"}
_BYE = {"bye", "goodbye", "see you", "see ya", "cya", "good bye", "take care", "bye bye", "later"}
_WHO = {"who are you", "what are you", "what is your name", "whats your name", "your name", "introduce yourself", "tell me about yourself"}
_HELP = {"help", "what can you do", "how do you work", "how does this work", "what do you do", "how can you help", "what can i ask", "what can i ask you", "how to use", "how to use this"}
_OK = {"ok", "okay", "cool", "nice", "great", "awesome", "good", "got it", "alright", "k", "fine", "perfect", "wow", "lol"}


def _norm(text: str) -> str:
    t = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("'", ""))
    t = re.sub(r"(.)\1{2,}", r"\1", t)  # heyyyy -> hey
    return re.sub(r"\s+", " ", t).strip()


def reply(text: str, has_docs: bool) -> str | None:
    """Return a friendly reply for a small-talk message, or None when it should go to retrieval."""
    t = _norm(text)
    if not t or len(t) > 40:
        return None
    # compound greeting: "hello how are you", "hi how r u" -> drop the leading greeting and match the rest
    words = t.split()
    for n in (2, 1):
        head = " ".join(words[:n])
        if len(words) > n and (head in _GREET or re.fullmatch(r"h+i+|he+l+o+|he+y+", head)):
            rest = " ".join(words[n:])
            if rest in _HOW or rest in _WHO or rest in _HELP or rest in _THANKS:
                t = rest
                break
    tail = (" Ask me anything about your uploaded documents." if has_docs
            else " Upload a document on the Documents page, then ask me anything about it.")
    if t in _GREET or re.fullmatch(r"h+i+|he+l+o+|he+y+", t):
        return "Hi! I'm DocuMind." + tail
    if t in _HOW:
        return "Doing well, thanks for asking! I'm DocuMind, an assistant for your documents." + tail
    if t in _THANKS:
        return "You're welcome! Ask me another question whenever you like."
    if t in _BYE:
        return "Bye! Come back any time you have more questions."
    if t in _WHO:
        return ("I'm DocuMind. I answer questions from the documents you upload and cite where each answer came from. "
                "If the documents don't contain the answer, I'll say so instead of guessing.")
    if t in _HELP:
        return ("Upload PDFs, Word files, Markdown or images on the Documents page. Then ask questions here, for example "
                "\"What are the requirements for this role?\" or \"Summarise the refund policy\". Answers include citations.")
    if t in _OK:
        return "Great! What would you like to know about your documents?"
    return None
