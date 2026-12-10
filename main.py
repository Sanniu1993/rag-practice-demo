from fastapi import FastAPI

from app.api.router import api_router

app = FastAPI(title="企业制度知识库")
app.include_router(api_router)
