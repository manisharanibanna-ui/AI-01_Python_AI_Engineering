from pydantic import BaseModel, Field, ValidationError, field_validator


class SupportTicket(BaseModel):
    id: int
    email: str
    priority: int = Field(ge=1, le=5)
    tags: list[str]

    @field_validator("email")
    @classmethod
    def email_must_look_valid(cls, value: str) -> str:
        value = value.strip()
        if "@" not in value or "." not in value.split("@")[-1]:
            raise ValueError("Enter a valid email address")
        return value


good_ticket = {
    "id": 101,
    "email": "customer@example.com",
    "priority": 3,
    "tags": ["login", "account"],
}

bad_ticket = {
    "id": "not-a-number",
    "email": "invalid-email",
    "priority": 8,
    "tags": ["payment"],
}

# Validate valid input
ticket = SupportTicket(**good_ticket)
print("VALID TICKET")
print(ticket)
print("JSON:")
print(ticket.model_dump_json())

# Validate invalid input
print("\\nINVALID TICKET")
try:
    SupportTicket(**bad_ticket)
except ValidationError as error:
    print(error)
