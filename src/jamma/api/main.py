from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from jamma.models.registry import ModelRegistry
from jamma.models.parser import ModelfileParser

app = FastAPI(title="Jamma API")
registry = ModelRegistry()


class CreateModelRequest(BaseModel):
    name: str
    content: str


@app.get("/api/tags")
async def list_tags():
    return {"models": [{"name": name} for name in registry.list_models()]}


@app.post("/api/create")
async def create_model(request: CreateModelRequest):
    try:
        image, volumes, model_path, runtime_args = ModelfileParser.parse(
            request.content
        )
        config = ModelfileParser.create_config(image, volumes, model_path, runtime_args)
        registry.add_model(request.name, config)
        return {"status": "success", "model": request.name}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
