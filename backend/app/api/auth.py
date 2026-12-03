from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import User
from ..ratelimit import RULES, enforce, limit, store, too_many
from ..schemas import LoginIn, PasswordChangeIn, PreferencesIn, SignupIn, UserOut
from ..security import clear_session_cookie, create_token, current_user, hash_password, set_session_cookie, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/signup", response_model=UserOut, status_code=201, dependencies=[Depends(limit("signup"))])
def signup(body: SignupIn, response: Response, db: Session = Depends(get_db)):
    if db.scalar(select(User).where(User.email == body.email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(email=body.email, name=body.name.strip(), password_hash=hash_password(body.password), preferences={})
    db.add(user)
    db.commit()
    set_session_cookie(response, create_token(user.id, user.token_version))
    return user


@router.post("/guest", response_model=UserOut, status_code=201, dependencies=[Depends(limit("guest"))])
def guest(response: Response, db: Session = Depends(get_db)):
    """One-click guest workspace for judges and first-time visitors (random credentials, private to this browser)."""
    import secrets
    tag = secrets.token_hex(5)
    user = User(email=f"guest-{tag}@guest.civiclens.app", name="Guest", password_hash=hash_password(secrets.token_urlsafe(24)),
                preferences={"guest": True})
    db.add(user)
    db.commit()
    set_session_cookie(response, create_token(user.id, user.token_version))
    return user


@router.post("/login", response_model=UserOut, dependencies=[Depends(limit("login"))])
def login(body: LoginIn, response: Response, db: Session = Depends(get_db)):
    # Failed attempts are also counted per email, so rotating IPs does not help a password guesser
    failures_key = f"login_failures:{body.email.lower()}"
    retry = store.blocked(failures_key, RULES["login_failures"])
    if retry:
        raise too_many(retry)
    user = db.scalar(select(User).where(User.email == body.email))
    if not user or not verify_password(body.password, user.password_hash):
        store.hit(failures_key, RULES["login_failures"])
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    store.clear(failures_key)
    set_session_cookie(response, create_token(user.id, user.token_version))
    return user


@router.post("/logout", status_code=204)
def logout(response: Response):
    clear_session_cookie(response)
    response.status_code = 204
    return response


@router.post("/logout-all", status_code=204)
def logout_everywhere(response: Response, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Sign out every browser: bumping the token version makes all issued sessions invalid."""
    user.token_version += 1
    db.commit()
    clear_session_cookie(response)
    response.status_code = 204
    return response


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user


@router.post("/password", status_code=204)
def change_password(body: PasswordChangeIn, response: Response, user: User = Depends(current_user), db: Session = Depends(get_db)):
    enforce("password", user.id)
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    # A new password signs out every other session; this browser gets a fresh cookie
    user.token_version += 1
    db.commit()
    set_session_cookie(response, create_token(user.id, user.token_version))
    response.status_code = 204
    return response


@router.put("/preferences", response_model=UserOut)
def set_preferences(body: PreferencesIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    allowed = {k: v for k, v in body.preferences.items() if k in {"onboarding", "currency", "default_goal", "country", "city", "budget", "plan_type", "industry"}}
    user.preferences = {**(user.preferences or {}), **allowed}
    db.commit()
    return user


@router.delete("/account", status_code=204)
def delete_account(response: Response, user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.delete(user)
    db.commit()
    clear_session_cookie(response)
    response.status_code = 204
    return response
