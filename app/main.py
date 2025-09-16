from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import re
import json
import os
import httpx
import asyncio
from io import BytesIO

# Fix base URL to avoid duplicate /v1 in request path
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://10.0.141.160:8010")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen-instruct")
JAVA_API_URL = os.environ.get("JAVA_API_URL", "http://localhost:8080/generate/project")

app = FastAPI(
    title="JSON Maker (Qwen Instruct)",
    description="Analyze Java microservices and produce intelligent JSON summaries using Qwen Instruct model",
    version="1.0.0"
)
class DependencyLinks(BaseModel):
    internal: List[str] = []
    external: List[str] = []

class MicroserviceItem(BaseModel):
    name: str
    description: str
    dependencies: DependencyLinks
    classes: List[str] = []

class Interconnection(BaseModel):
    source: str
    target: str
    description: str

class MicroserviceRequest(BaseModel):
    microservices: List[MicroserviceItem]
    interconnections: Optional[List[Interconnection]] = None

async def call_qwen_instruct_async(prompt: str) -> str:
    async with httpx.AsyncClient(base_url=QWEN_BASE_URL, timeout=7200.0) as client:
        payload = {
            "model": QWEN_MODEL,
            "messages": [
                {"role": "system", "content": "You are an assistant that generates Java microservices JSON specs."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 4096,
            "temperature": 0,
            "top_p": 1
        }
        response = await client.post("/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

@app.post("/construct-json")
async def analyze_microservices(request_data: MicroserviceRequest = Body(...)):
    async def generate_detail(micro: MicroserviceItem):
        detail_prompt = f"""You are an assistant that generates only the microservice details (no project/package info).

From this info:
Name: {micro.name}
Description: {micro.description}
Dependencies (internal): {', '.join(micro.dependencies.internal)}
Dependencies (external): {', '.join(micro.dependencies.external)}
Classes: {chr(10).join(micro.classes)}

Fill ONLY this JSON template:

{{
  "microserviceName": "string",
  "groupId": "string",
  "artifactId": "string",
  "description": "string",
  "controllerModel": {{
    "controllerClassName": "string",
    "restControllerEndpoint": "string",
    "controllerMethods": [
      {{
        "methodName": "string",
        "returnType": "string",
        "methodArguments": [
          {{
            "argumentName": "string",
            "dataType": "string",
            "parameterAnnotation": "string"
          }}
        ],
        "httpMethod": "string",
        "endPoint": "string",
        "description": "string"
      }}
    ]
  }},
  "serviceClassName": "string",
  "entity": {{
    "entityName": "string",
    "entityFields": [
      {{
        "fieldName": "string",
        "dataType": "string"
      }}
    ]
  }},
  "portNumber": "string",
  "dataSourceDetails": {{
    "portNumber": "string",
    "databaseName": "string",
    "userName": "string",
    "password": "string"
  }},
  "dependentOn": "string"
}}

Your response must be ONLY the above JSON object, parseable by Python's json.loads().
"""
        llm_output = await call_qwen_instruct_async(detail_prompt)
        match = re.search(r"\{.*\}", llm_output, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {"raw_output": llm_output}
        return {"raw_output": llm_output}

    tasks = [generate_detail(m) for m in request_data.microservices]
    microservice_details_list = await asyncio.gather(*tasks)

    wrapper_prompt = f"""You are an assistant that generates the top-level project JSON for Java microservices.

Here are all the microservice details:
{json.dumps(microservice_details_list, indent=2)}

Fill and return this JSON template with values inferred from the microservices:

{{
  "projectName": "string",
  "groupId": "string",
  "artifactId": "string",
  "microserviceDetailsList": [ ... ]
}}

Where microserviceDetailsList is exactly as shown above, with no change.
Your response must be ONLY the JSON object, parseable by Python's json.loads().
"""
    llm_output = await call_qwen_instruct_async(wrapper_prompt)
    match = re.search(r"\{.*\}", llm_output, re.DOTALL)
    project_payload = None
    if match:
        try:
            project_payload = json.loads(match.group(0))
        except Exception:
            project_payload = None

    if not project_payload or "projectName" not in project_payload or "microserviceDetailsList" not in project_payload:
        print("Raw LLM output (project):", llm_output)
        raise HTTPException(status_code=500, detail="LLM did not return a valid project JSON.")

    async with httpx.AsyncClient(timeout=7200.0) as client:
        try:
            print("Payload sent to Java API:", project_payload)
            java_response = await client.post(JAVA_API_URL, json=project_payload)
            java_response.raise_for_status()
            zip_bytes = java_response.content
        except httpx.HTTPStatusError as exc:
            try:
                content = exc.response.text
            except Exception:
                content = "<no response content>"
            detail_msg = f"Java API returned status code {exc.response.status_code} with body: {content}"
            raise HTTPException(status_code=exc.response.status_code, detail=detail_msg)
        except httpx.RequestError as exc:
            raise HTTPException(status_code=500, detail=f"Request error when calling Java API: {exc}")
    print("Java API Content-Disposition header:", java_response.headers.get("Content-Disposition"))
    return StreamingResponse(BytesIO(zip_bytes), media_type="application/zip",
                             headers={"Content-Disposition": "attachment; filename=microservices.zip"})

@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "model": QWEN_MODEL,
        "qwen_base_url": QWEN_BASE_URL
    }
