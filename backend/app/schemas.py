from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

Fuel = Literal["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
Area = Literal["lamps", "suspension", "tyres", "brakes", "visibility", "body", "emissions", "steering"]


class Vehicle(BaseModel):
    # names of makes and models use letters, digits, spaces and a few marks; anything else is refused
    make: str = Field(min_length=1, max_length=40, pattern=r"^[\w][\w .&'/+()-]*$", examples=["FORD"])
    model: str = Field(min_length=1, max_length=60, pattern=r"^[\w][\w .&'/+()-]*$", examples=["FIESTA"])
    fuel: Fuel = "Petrol"
    first_use_date: date = Field(description="Date the car was first registered", examples=["2014-03-01"])
    mileage: int = Field(gt=0, lt=500_000, description="Current odometer reading in miles")
    engine_cc: Optional[int] = Field(default=None, ge=0, le=8000, description="Engine size in cc; leave empty if unknown")
    postcode_area: Optional[str] = Field(default=None, pattern=r"^[A-Za-z]{1,2}$",
                                         description="First letters of the test centre's postcode, e.g. M or SW")
    test_date: Optional[date] = Field(default=None, description="Planned test date; defaults to today")

    @field_validator("engine_cc")
    @classmethod
    def plausible_engine(cls, value):
        if value is not None and 0 < value < 500:
            raise ValueError("engine_cc must be 0 (electric) or between 500 and 8000")
        return value

    @model_validator(mode="after")
    def plausible_age(self):
        reference = self.test_date or date.today()
        age = (reference - self.first_use_date).days / 365.25
        if age < 0:
            raise ValueError("first_use_date is after the test date")
        if age > 60:
            raise ValueError("vehicles older than 60 years are outside the range the model was trained on")
        return self


class PreviousTest(BaseModel):
    """The car's last MOT, as shown in its MOT history."""
    result: Literal["pass", "fail"] = Field(description="Result of the FIRST attempt at the last MOT. A car that failed and "
                                                        "passed after a repair or a retest counts as fail, as in the training data")
    test_date: Optional[date] = None
    mileage: Optional[int] = Field(default=None, gt=0, lt=500_000)
    advisories: Optional[int] = Field(default=None, ge=0, le=50,
                                      description="Number of advisory notes, if more than the areas listed")
    advisory_areas: list[Area] = Field(default_factory=list, description="One entry per advisory note; empty means none")
    failed_areas: list[Area] = Field(default_factory=list, description="One entry per failure item")
    minor_defects: int = Field(default=0, ge=0, le=50)


class PredictRequest(BaseModel):
    vehicle: Vehicle
    previous_test: Optional[PreviousTest] = None

    @model_validator(mode="after")
    def previous_test_fits_the_vehicle(self):
        previous = self.previous_test
        if previous is None:
            return self
        if previous.result == "pass" and previous.failed_areas:
            raise ValueError("previous_test: failed_areas can only be given when the result is fail")
        reference = self.vehicle.test_date or date.today()
        if previous.test_date is not None:
            if previous.test_date >= reference:
                raise ValueError("previous_test: test_date must be before the date of this test")
            if previous.test_date < self.vehicle.first_use_date:
                raise ValueError("previous_test: test_date is before the car was first registered")
        if previous.mileage is not None and previous.mileage > self.vehicle.mileage:
            raise ValueError("previous_test: mileage is higher than the current mileage")
        return self


class AreaRisk(BaseModel):
    area: Area
    label: str
    probability: float
    typical: float = Field(description="Share of all tested cars that fail on this area")
    manual_section: str


class Factor(BaseModel):
    feature: str
    description: str
    effect: Literal["raises", "lowers"]


class PredictResponse(BaseModel):
    fail_probability: float
    risk_band: Literal["low", "medium", "high"]
    average_fail_rate: float
    problem_areas: list[AreaRisk]
    factors: list[Factor]
    used_previous_test: bool
    notes: list[str] = Field(default_factory=list, description="Things about this request that limit the estimate")
    model_version: str


class Question(BaseModel):
    # the size limit here only bounds the payload; the friendlier length check is in guardrails.screen_input
    question: str = Field(min_length=1, max_length=2000, examples=["What is the minimum tyre tread depth?"])


class Source(BaseModel):
    number: Optional[int] = None
    id: Optional[str] = None
    title: str
    section: str
    url: str


class Answer(BaseModel):
    answer: str
    answered: bool
    sources: list[Source]


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000,
                         examples=["My 2014 Ford Fiesta petrol has 82,000 miles and its MOT is on 14 March. What should I check?"])
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$",
                                      description="Send the id returned by the previous reply to continue a conversation")


class Action(BaseModel):
    type: Literal["case_saved", "checklist_pdf", "calendar_reminder"]
    case_id: str
    url: Optional[str] = None
    remind_on: Optional[str] = None
    items: Optional[int] = None


class AgentResponse(BaseModel):
    answer: str
    session_id: str
    blocked: bool
    vehicle: Optional[dict] = Field(default=None, description="The car the prediction was made for")
    prediction: Optional[PredictResponse] = None
    sources: list[Source]
    actions: list[Action]
    tools_used: list[str]
    checks: dict
