from fastapi import FastAPI, UploadFile, HTTPException, status, File, Form
from fastapi.middleware.cors import CORSMiddleware

from app.dependencies import face_model
from app.api.routes import router
app = FastAPI()
app.include_router(router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


