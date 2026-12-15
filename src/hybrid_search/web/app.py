"""Minimal Flask UI standing in for the CKAN search templates.

Access control here is a DEMO: the role comes from the X-Demo-Role header.
In CKAN, roles come from CKAN authentication and auth functions.
"""

from __future__ import annotations

from flask import Flask, abort, redirect, render_template, request, url_for

from hybrid_search.rules.query_validator import ValidationError
from hybrid_search.services.coordinator import SearchUnavailableError

REVIEW_ROLES = {"reviewer", "admin"}


def create_app(coordinator):
    app = Flask(__name__)
    _register_search_routes(app, coordinator)
    _register_review_routes(app, coordinator)
    return app


def _role() -> str:
    return request.headers.get("X-Demo-Role", "public")


def _register_search_routes(app, coordinator) -> None:
    store = coordinator.store

    @app.get("/")
    def index():
        return render_template("search.html", resp=None, error=None, args={})

    @app.get("/search")
    def search():
        args = {
            "q": request.args.get("q", ""),
            "mode": request.args.get("mode", "hybrid"),
            "filters": {
                "organization": request.args.get("organization", ""),
                "format": request.args.get("format", ""),
            },
            "page": request.args.get("page", "1"),
        }
        try:
            resp = coordinator.search(args)
        except ValidationError as exc:
            return render_template(
                "search.html", resp=None, error=f"{exc.field}: {exc.message}", args=args
            ), 400
        except SearchUnavailableError:
            return render_template("unavailable.html"), 503
        return render_template("search.html", resp=resp, error=None, args=args)

    @app.post("/feedback")
    def feedback():
        try:
            judgment = int(request.form["judgment"])
        except (KeyError, ValueError):
            abort(400)
        if judgment not in (0, 1, 2):
            abort(400)
        store.add_user_feedback(request.form.get("request_id"), request.form.get("package_id"), judgment)
        return render_template("thanks.html")


def _register_review_routes(app, coordinator) -> None:
    store = coordinator.store

    def require_reviewer():
        if _role() not in REVIEW_ROLES:
            coordinator._log("access_denied", "-", path=request.path, role=_role())
            abort(403)

    @app.get("/review")
    def review_queue():
        require_reviewer()
        return render_template("review.html", items=store.pending_reviews())

    @app.post("/review/<int:review_id>")
    def review_decide(review_id: int):
        require_reviewer()
        decision = request.form.get("decision", "")
        judgment = {"accepted": 2, "corrected": 1, "rejected": 0}.get(decision)
        if judgment is None:
            abort(400)
        store.decide_review(
            review_id,
            decision,
            request.headers.get("X-Demo-User", "reviewer-1"),
            judgment,
            request.form.get("corrected_value"),
        )
        return redirect(url_for("review_queue"))

    @app.get("/admin/logs")
    def admin_logs():
        require_reviewer()
        return {"events": store.events()}


def main() -> None:  # pragma: no cover - manual run helper
    from hybrid_search.bootstrap import build_coordinator
    from hybrid_search.config.settings import Settings, load_dotenv

    load_dotenv()
    create_app(build_coordinator(Settings.from_env())).run(port=5000)


if __name__ == "__main__":  # pragma: no cover
    main()
