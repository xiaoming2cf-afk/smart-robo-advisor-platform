"""Membership applications, class management and teacher read models."""

import secrets
from collections import defaultdict
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import Field, StringConstraints
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import engine
from .accounts import DB, Body, Student, Teacher, commit, me, record
from .database import Account, Classroom, Event, Experiment, Member
from .grades import spreadsheet

router = APIRouter()


class ClassName(Body):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]


class Join(Body):
    code: str = Field(min_length=1, max_length=20)


class Decision(Body):
    action: Literal["approve", "reject", "remove"]


def classes(db: Session, user: Account, class_id: int | None = None) -> list[dict]:
    query = select(Classroom, Account.name).join(Account, Account.id == Classroom.teacher_id)
    members = select(Member)
    if class_id is not None:
        query = query.where(Classroom.id == class_id)
        members = members.where(Member.class_id == class_id)
    result = {}
    for group, teacher_name in db.execute(query.order_by(Classroom.id.desc())):
        manage = user.admin or group.teacher_id == user.id
        result[group.id] = dict(id=group.id, name=group.name, teacherName=teacher_name,
                                teacherId=group.teacher_id, code=group.code if manage else "",
                                members=[], canManage=manage)
    for member in db.scalars(members.order_by(Member.student_id)):
        group = result.get(member.class_id)
        if group and (group["canManage"] or member.status == "approved"):
            group["members"].append(dict(studentId=member.student_id, status=member.status))
    return list(result.values())


def managed(db: Session, user: Account, class_id: int) -> Classroom:
    group = db.get(Classroom, class_id)
    if not group:
        raise HTTPException(404, "未找到班级。")
    if not user.admin and group.teacher_id != user.id:
        raise HTTPException(403, "只有任课教师或管理员可以管理此班级。")
    return group


def save_class(db: Session, user: Account, group: Classroom, action: str) -> dict:
    if not group.name.isprintable():
        raise HTTPException(422, "请检查班级名称。")
    db.add(group)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "班级名称已存在，请换一个名称。") from exc
    record(db, user, action, classId=group.id, name=group.name)
    db.commit()
    return classes(db, user, group.id)[0]


@router.post("/classes")
def create(data: ClassName, db: DB, user: Teacher):
    code = "".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
    return save_class(db, user, Classroom(teacher_id=user.id, name=data.name, code=code), "class_create")


@router.post("/classes/{class_id}/rename")
def rename(class_id: int, data: ClassName, db: DB, user: Teacher):
    group = managed(db, user, class_id)
    group.name = data.name
    return save_class(db, user, group, "class_rename")


@router.post("/join")
def join(data: Join, request: Request, db: DB, user: Student):
    request.app.state.throttle.check(f"join:{user.id}", 20)
    group = db.scalar(select(Classroom).where(Classroom.code == data.code.strip().upper()))
    if not group:
        raise HTTPException(404, "没有找到这个班级，请向任课教师核对班级码。")
    member = db.get(Member, (group.id, user.id))
    if member and member.status != "rejected":
        raise HTTPException(409, "已加入该班或已提交申请，请查看个人账户。")
    if not member:
        member = Member(class_id=group.id, student_id=user.id)
        db.add(member)
    member.status = "pending"
    record(db, user, "class_apply", classId=group.id)
    commit(db, "已提交入班申请。")
    return me(request, db, user)


@router.post("/classes/{class_id}/members/{student_id}")
def decide(class_id: int, student_id: int, data: Decision, db: DB, user: Teacher):
    managed(db, user, class_id)
    member = db.get(Member, (class_id, student_id))
    if not member:
        raise HTTPException(404, "未找到该班级成员或申请。")
    if data.action == "remove":
        db.delete(member)  # Preserve the student's account, other classes and all grades.
    else:
        changed = db.execute(update(Member).where(
            Member.class_id == class_id, Member.student_id == student_id, Member.status == "pending",
        ).values(status="approved" if data.action == "approve" else "rejected"))
        if not changed.rowcount:
            raise HTTPException(409, "申请状态已变更，请刷新后重试。")
    record(db, user, "member_" + data.action, classId=class_id, studentId=student_id)
    db.commit()
    return classes(db, user, class_id)[0]


def students(db: Session, class_id: int | None = None) -> list[dict]:
    query = select(Account, Experiment).outerjoin(Experiment).where(Account.role == "student")
    if class_id is not None:
        query = query.join(Member, Member.student_id == Account.id).where(
            Member.class_id == class_id, Member.status == "approved")
    return [dict(**user.public(), simulation=run.snapshot if run else None,
                 updatedAt=run.updated_at if run else None)
            for user, run in db.execute(query.order_by(Account.student_no))]


@router.get("/dashboard")
def dashboard(db: DB, user: Teacher, after: str | None = Query(default=None, max_length=64)):
    # Every mutation records a single event in its own transaction. Count committed
    # events so an out-of-order commit on PostgreSQL cannot skip a classroom change.
    count = db.scalar(select(func.count()).select_from(Event))
    cursor = f"{user.id}.{int(user.admin)}.{count}"
    if cursor == after:
        return {"unchanged": True}
    return dict(cursor=cursor, classes=classes(db, user), students=students(db), catalog=engine.catalog())


@router.get("/grades.xlsx")
def export_grades(db: DB, user: Teacher, classId: int | None = Query(default=None, ge=1)):
    groups = classes(db, user, classId)
    if classId is not None and not groups:
        raise HTTPException(404, "未找到班级。")
    enrolled = defaultdict(list)
    for group in groups:
        for member in group["members"]:
            if member["status"] == "approved":
                enrolled[member["studentId"]].append(group["name"])
    rows = students(db, classId)
    record(db, user, "grades_export", classId=classId, count=len(rows))
    db.commit()
    return Response(spreadsheet(rows, enrolled, engine.catalog()),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": 'attachment; filename="simulation-grades.xlsx"'})
