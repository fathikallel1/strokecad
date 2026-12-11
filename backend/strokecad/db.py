"""Database (SQLite by default, any SQLAlchemy URL via STROKECAD_DB)."""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import secrets

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .settings import settings


def now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    full_name: Mapped[str] = mapped_column(String(128), default="")
    role: Mapped[str] = mapped_column(String(16), default="medecin")      # admin | medecin | manipulateur
    pw_hash: Mapped[str] = mapped_column(String(256))
    lang: Mapped[str] = mapped_column(String(2), default="en")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now)


class Token(Base):
    __tablename__ = "tokens"
    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    cin: Mapped[str | None] = mapped_column(String(8), unique=True, nullable=True)
    ipp: Mapped[str | None] = mapped_column(String(32), nullable=True)
    last_name: Mapped[str] = mapped_column(String(128), default="")
    first_name: Mapped[str] = mapped_column(String(128), default="")
    birth_date: Mapped[str | None] = mapped_column(String(10), nullable=True)   # YYYY-MM-DD
    sex: Mapped[str | None] = mapped_column(String(1), nullable=True)           # M | F
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now)
    exams: Mapped[list["Exam"]] = relationship(back_populates="patient", cascade="all, delete-orphan")


class Exam(Base):
    __tablename__ = "exams"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"))
    exam_date: Mapped[str | None] = mapped_column(String(10), nullable=True)
    onset_hours: Mapped[float | None] = mapped_column(Float, nullable=True)     # délai depuis le début des symptômes
    onset_unknown: Mapped[bool] = mapped_column(Boolean, default=False)
    manufacturer: Mapped[str] = mapped_column(String(64), default="")
    scanner: Mapped[str] = mapped_column(String(64), default="")
    field_t: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="nifti")           # nifti | dicom
    folder: Mapped[str] = mapped_column(String(512))
    files: Mapped[dict] = mapped_column(JSON, default=dict)                     # role -> relative path
    provenance: Mapped[dict] = mapped_column(JSON, default=dict)
    created_by: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now)
    patient: Mapped[Patient] = relationship(back_populates="exams")
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="exam", cascade="all, delete-orphan")


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(primary_key=True)
    exam_id: Mapped[int] = mapped_column(ForeignKey("exams.id"))
    status: Mapped[str] = mapped_column(String(16), default="queued")          # queued | running | done | error
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    folder: Mapped[str] = mapped_column(String(512), default="")
    decisions: Mapped[dict] = mapped_column(JSON, default=dict)                 # comp -> {"kept": bool, "by", "at"}
    state: Mapped[str] = mapped_column(String(16), default="brouillon")        # brouillon | enregistre | valide
    comment: Mapped[str] = mapped_column(Text, default="")
    validated_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    validated_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    created_by: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    exam: Mapped[Exam] = relationship(back_populates="analyses")


class Audit(Base):
    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[dt.datetime] = mapped_column(DateTime, default=now)
    username: Mapped[str] = mapped_column(String(64), default="")
    action: Mapped[str] = mapped_column(String(64))
    target: Mapped[str] = mapped_column(String(64), default="")
    detail: Mapped[str] = mapped_column(Text, default="")


engine = create_engine(settings.db_url, connect_args={"check_same_thread": False} if settings.db_url.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def hash_password(pw: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 200_000).hex()
    return f"pbkdf2${salt}${h}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt, _h = stored.split("$")
    except ValueError:
        return False
    return secrets.compare_digest(hash_password(pw, salt), stored)


def init_db():
    os.makedirs(settings.data_dir, exist_ok=True)
    Base.metadata.create_all(engine)
    with SessionLocal() as s:
        if s.scalar(select(User).limit(1)) is None:
            s.add(User(username="admin", full_name="Administrateur", role="admin",
                       pw_hash=hash_password(settings.initial_admin_password), must_change_password=True))
            s.commit()


def audit(s, username, action, target="", detail=""):
    s.add(Audit(username=username, action=action, target=str(target), detail=detail))
