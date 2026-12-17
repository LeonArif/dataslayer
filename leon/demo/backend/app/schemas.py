"""Bentuk request / response API."""
from __future__ import annotations

from pydantic import BaseModel, Field

CHEAT_ACTIONS = ["Looking_Under_the_Desk", "Reading_Hidden_Notes", "Repeated_Peeking", "Using_Smartwatch"]
NORMAL_ACTIONS = ["Checking_Smartwatch", "Looking_Around", "Thinking", "Writing_Answers"]
ACTIONS = CHEAT_ACTIONS + NORMAL_ACTIONS  # urutan sama dengan kepala 8 aksi model B


class ActionScore(BaseModel):
    name: str
    label: str
    is_cheat: bool
    probability: float = Field(ge=0, le=1)


class ComponentScore(BaseModel):
    name: str
    weight: float
    score: float = Field(description="Skor mentah komponen (peluang cheat)")
    rank: float = Field(description="Skor yang sudah disamakan skalanya, dipakai di rata-rata berbobot")


class Prediction(BaseModel):
    verdict: str = Field(description="'cheat' atau 'normal'")
    cheat_probability: float = Field(ge=0, le=1, description="Rata-rata 30 frame dari jumlah probabilitas 4 aksi cheat")
    threshold: float
    top_action: str
    actions: list[ActionScore]
    frame_cheat_probability: list[float] = Field(description="Probabilitas cheating tiap frame (30 nilai)")
    n_frames: int
    inference_ms: float
    is_mock: bool
    score_label: str = "Probabilitas cheat"
    components: list[ComponentScore] | None = Field(default=None, description="Skor tiap komponen (hanya backend blend)")


class ModelInfo(BaseModel):
    name: str
    backend: str
    is_mock: bool
    device: str
    threshold: float
    input_size: list[int]
    frames_per_clip: int
    actions: list[str]
    note: str
    score_label: str = "Probabilitas cheat"


class Health(BaseModel):
    status: str
    model_loaded: bool
    backend: str
    is_mock: bool


class SampleItem(BaseModel):
    id: str
    n_frames: int
    thumbnail_url: str
    frames_url: str


class AnalysisSecond(BaseModel):
    second: int = Field(description="Detik ke-n dalam video (mulai 0)")
    score: float
    verdict: str
    top_action: str
    ms: float


class Segment(BaseModel):
    start: int
    end: int = Field(description="Detik akhir (tidak termasuk)")


class AnalysisJob(BaseModel):
    job_id: str
    status: str = Field(description="running | done | cancelled | error")
    filename: str
    start_second: int
    total_seconds: int
    done_seconds: int
    duration: float
    elapsed_ms: float
    threshold: float
    score_label: str
    results: list[AnalysisSecond]
    flagged_segments: list[Segment]
    error: str | None = None
