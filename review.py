# review.py -- a teacher reviews the system's score (human in the loop)
#
# results.accuracy        = the system's (AI) score. It is never overwritten.
# results.review_status   = pending | approved | adjusted
# results.final_accuracy  = the teacher's decision (NULL until reviewed)
#
# Everywhere the app shows a score it gets the FINAL score in "accuracy"
# (teacher's score if reviewed, otherwise the system's) and the original in "ai_accuracy".
import json
import math
from typing import Optional

from fastapi import Header, HTTPException
from pydantic import BaseModel

import db

# Use RESULT_SELECT + "WHERE ..." to read results together with their review data.
RESULT_SELECT = (
    "SELECT r.id, r.user_id, r.passage_id, r.accuracy, r.result_json, r.created_at, "
    "r.review_status, r.final_accuracy, r.teacher_comment, r.reviewed_at, "
    "t.first_name AS rv_first, t.last_name AS rv_last "
    "FROM results r LEFT JOIN users t ON t.id = r.reviewed_by "
)


def result_row_json(r):
    """One result, in the shape the app expects."""
    ai = r["accuracy"]
    final = r["final_accuracy"] if r["final_accuracy"] is not None else ai
    reviewer = " ".join(x for x in (r["rv_first"], r["rv_last"]) if x) or None
    return {
        "id": r["id"],
        "passage_id": r["passage_id"],
        "accuracy": final,               # the score to show (final)
        "ai_accuracy": ai,               # the system's original score
        "created_at": r["created_at"],
        "result": json.loads(r["result_json"]),
        "review_status": r["review_status"] or "pending",
        "teacher_comment": r["teacher_comment"] or "",
        "reviewed_at": r["reviewed_at"],
        "reviewed_by": reviewer,
    }


class ReviewBody(BaseModel):
    action: str                          # "approve" | "adjust"
    accuracy: Optional[float] = None     # required for "adjust" (0 to 100)
    comment: str = ""                    # optional, up to 500 characters


def register(app, require_teacher):
    """Adds the review endpoint to the app (called from main.py)."""

    @app.post("/teacher/results/{result_id}/review")
    def review_result(result_id: int, body: ReviewBody, authorization: Optional[str] = Header(None)):
        teacher = require_teacher(authorization)      # students get 403 here
        comment = (body.comment or "").strip()[:500]
        action = (body.action or "").strip().lower()

        with db.conn() as c:
            r = c.execute("SELECT id, accuracy FROM results WHERE id=?", (result_id,)).fetchone()
            if not r:
                raise HTTPException(404, "Result not found.")
            ai = float(r["accuracy"])

            if action == "approve":
                final, status = ai, "approved"
            elif action == "adjust":
                if body.accuracy is None or not math.isfinite(body.accuracy) or not (0 <= body.accuracy <= 100):
                    raise HTTPException(400, "Enter a score from 0 to 100.")
                final = round(float(body.accuracy), 1)
                # same number as the system's = the teacher agrees with it
                status = "approved" if abs(final - ai) < 0.05 else "adjusted"
                if status == "approved":
                    final = ai
            else:
                raise HTTPException(400, "Unknown review action.")

            c.execute(
                "UPDATE results SET review_status=?, final_accuracy=?, teacher_comment=?, "
                "reviewed_by=?, reviewed_at=datetime('now') WHERE id=?",
                (status, final, comment, teacher["id"], result_id),
            )
            row = c.execute(RESULT_SELECT + "WHERE r.id=?", (result_id,)).fetchone()
        return result_row_json(row)