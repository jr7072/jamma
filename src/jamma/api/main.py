from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from jamma.models.registry import ModelRegistry
from jamma.models.parser import ModelfileParser
from jamma.models.inspector import ModelInspector
from jamma.config import JAMMA_MODEL_DIR
import os


app = FastAPI(title="Jamma API")
registry = ModelRegistry()


class CreateModelRequest(BaseModel):
    name: str
    content: str


@app.get("/api/tags")
async def list_tags():
    models_list = []
    for name, config in registry.models.items():
        models_list.append(
            {
                "name": name,
                "model": name,
                "modified_at": config.metadata.get("created_at"),
                "size": config.size,
                "digest": config.digest,
                "details": config.details,
                "capabilities": config.capabilities,
            }
        )
    return {"models": models_list}


@app.post("/api/create")
async def create_model(request: CreateModelRequest):
    try:
        image, volumes, model_path, runtime_args = ModelfileParser.parse(
            request.content
        )

        filename = model_path.split("/")[-1]
        host_path = os.path.join(JAMMA_MODEL_DIR, filename)

        # Get detailed metadata
        details = ModelInspector.inspect_gguf(host_path) or {}

        # Get file size and digest
        size = os.path.getsize(host_path)
        digest = ModelfileParser.calculate_digest(host_path)

        config = ModelfileParser.create_config(
            image, volumes, model_path, runtime_args, details, size, digest
        )
        registry.add_model(request.name, config)
        return {"status": "success", "model": request.name}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
