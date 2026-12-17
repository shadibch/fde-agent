"""Pydantic models: tool inputs (become JSON schemas for the LLM) and webhook payloads."""

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field

# ---------- Tool inputs ----------
# The class docstring becomes the tool description the model reads. Write it like a prompt.


class SearchKnowledgeBase(BaseModel):
    """Search the clinic knowledge base (prices, services, opening hours, doctors, policies).
    Always use this before stating any price, service, hour or policy."""

    query: str = Field(description="Search query, in the patient's language")


class CheckAvailability(BaseModel):
    """Get free appointment slots for a specialty on a given date."""

    specialty: str = Field(description="e.g. dentistry, dermatology, pediatrics")
    date: dt.date = Field(description="ISO date YYYY-MM-DD")


class BookAppointment(BaseModel):
    """Book a slot. Only call after the patient explicitly confirmed the exact slot."""

    patient_name: str = Field(min_length=2)
    phone: str = Field(pattern=r"^\+?\d{8,15}$", description="International format")
    slot_id: str = Field(description="slot_id returned by check_availability")


# ---------- WhatsApp Cloud API webhook ----------


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class WAText(_Loose):
    body: str


class WAMessage(_Loose):
    id: str
    from_: str = Field(alias="from")
    type: str
    text: WAText | None = None


class WAValue(_Loose):
    messages: list[WAMessage] = []


class WAChange(_Loose):
    value: WAValue


class WAEntry(_Loose):
    changes: list[WAChange] = []


class WAWebhook(_Loose):
    object: str
    entry: list[WAEntry] = []

    def text_messages(self) -> list[WAMessage]:
        return [
            m
            for e in self.entry
            for c in e.changes
            for m in c.value.messages
            if m.type == "text" and m.text is not None
        ]


# ---------- Web chat ----------


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)
