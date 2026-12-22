"""Private review ledger. Stores review metadata and never the input recording."""

import json
import time
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.accounts import database, same_origin_write

router = APIRouter(prefix="/api/cases", tags=["Review ledger"])
SELECT = "SELECT id, title, source, model, beats, flagged, reviewed, state, notes, updated FROM review_cases"


class Case(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    source: Literal["reference", "signal", "image", "wfdb"]
    model: str = Field(min_length=1, max_length=40)
    beats: int = Field(ge=0, le=1300)
    flagged: int = Field(ge=0, le=1300)
    reviewed: int = Field(ge=0, le=1300)
    subject_id: str | None = Field(default=None, max_length=32)


class ReviewUpdate(BaseModel):
    state: Literal["open", "in_review", "closed"]
    notes: str = Field(default="", max_length=1000)


class StudySubject(BaseModel):
    code: str = Field(min_length=2, max_length=24, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]+$")


@router.get("/subjects")
def list_subjects(request: Request):
    with database() as query:
        rows = query("SELECT id, code FROM study_subjects WHERE account = ? ORDER BY code LIMIT 100",
                     (request.state.user,)).fetchall()
    return [{"id": key, "code": code} for key, code in rows]


@router.post("/subjects", status_code=201)
def create_subject(request: Request, subject: StudySubject):
    same_origin_write(request)
    key = uuid.uuid4().hex
    with database() as query:
        row = query("INSERT INTO study_subjects (id, account, code) VALUES (?, ?, ?) "
                    "ON CONFLICT(account, code) DO NOTHING RETURNING id",
                    (key, request.state.user, subject.code.upper())).fetchone()
        if not row:
            raise HTTPException(409, "That study ID already exists.")
    return {"id": key}


def item(row):
    keys = ("id", "title", "source", "model", "beats", "flagged", "reviewed", "state", "notes", "updated")
    return dict(zip(keys, row))


def log(query, case_id, event, detail, now):
    query("INSERT INTO review_events (id, case_id, event, detail, created) VALUES (?, ?, ?, ?, ?)",
          (uuid.uuid4().hex, case_id, event, json.dumps(detail), now))


@router.get("")
def list_cases(request: Request):
    with database() as query:
        rows = query(SELECT + " WHERE account = ? ORDER BY updated DESC, id DESC LIMIT 100",
                     (request.state.user,)).fetchall()
    return [item(row) for row in rows]


@router.post("", status_code=201)
def create_case(request: Request, case: Case):
    same_origin_write(request)
    title = case.title.strip()
    if not title or case.flagged > case.beats or case.reviewed > case.beats:
        raise HTTPException(422, "Enter a title and valid beat counts.")
    case_id, now = uuid.uuid4().hex, int(time.time())
    with database() as query:
        if case.subject_id and not query("SELECT id FROM study_subjects WHERE id = ? AND account = ?",
                                         (case.subject_id, request.state.user)).fetchone():
            raise HTTPException(404, "Study ID not found.")
        query("INSERT INTO review_cases (id, account, title, source, model, beats, flagged, reviewed, state, notes, updated) "
              "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
              (case_id, request.state.user, title, case.source, case.model, case.beats, case.flagged,
               case.reviewed, "open", "", now))
        if case.subject_id:
            query("INSERT INTO case_subjects (case_id, subject_id) VALUES (?, ?)", (case_id, case.subject_id))
        log(query, case_id, "Created", {"state": "open"}, now)
    return {"id": case_id}


@router.get("/{case_id}")
def get_case(request: Request, case_id: str):
    with database() as query:
        row = query(SELECT + " WHERE id = ? AND account = ?", (case_id, request.state.user)).fetchone()
        if not row:
            raise HTTPException(404, "Review not found.")
        subject = query("SELECT code FROM study_subjects JOIN case_subjects "
                        "ON study_subjects.id = case_subjects.subject_id WHERE case_id = ?", (case_id,)).fetchone()
        events = query("SELECT event, detail, created FROM review_events WHERE case_id = ? "
                       "ORDER BY created DESC, id DESC LIMIT 100", (case_id,)).fetchall()
    return {**item(row), "subject_code": subject[0] if subject else None,
            "events": [{"event": event, "detail": json.loads(detail), "time": time}
                                    for event, detail, time in events]}


@router.patch("/{case_id}")
def update_case(request: Request, case_id: str, update: ReviewUpdate):
    same_origin_write(request)
    now = int(time.time())
    with database() as query:
        row = query("UPDATE review_cases SET state = ?, notes = ?, updated = ? WHERE id = ? AND account = ? RETURNING id",
                    (update.state, update.notes, now, case_id, request.state.user)).fetchone()
        if not row:
            raise HTTPException(404, "Review not found.")
        log(query, case_id, "Review updated", {"state": update.state}, now)
    return {"id": case_id, "state": update.state}


@router.delete("/{case_id}", status_code=204)
def delete_case(request: Request, case_id: str):
    same_origin_write(request)
    with database() as query:
        row = query("DELETE FROM review_cases WHERE id = ? AND account = ? RETURNING id",
                    (case_id, request.state.user)).fetchone()
        if not row:
            raise HTTPException(404, "Review not found.")
