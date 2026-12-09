from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.db import models  # noqa: F401
from app.db.database import Base, engine
from app.monitoring.scheduler import start_scheduler

Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler = start_scheduler()
    yield
    scheduler.shutdown()


app = FastAPI(title="DriftGuard", version="0.2.0", lifespan=lifespan)
app.include_router(router)