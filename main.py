import io
import uuid
import os
from typing import List, Optional

import numpy as np
import cv2
import face_recognition
import psycopg2
import psycopg2.extras
from fastapi import FastAPI, UploadFile, HTTPException, Depends, Form, Path, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
from prometheus_fastapi_instrumentator import Instrumentator

# -------------------- Конфигурация --------------------
DB_CONFIG = os.environ.get(
    "DB_CONFIG",
    "dbname=faceapp user=postgres password=pass host=db port=5432"
)
SECRET_KEY = os.environ.get("JWT_SECRET", "сгенерировать_через_openssl_rand_hex_32")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/token")

# -------------------- Приложение --------------------
app = FastAPI()

# -------------------- Модели --------------------
class UploadResponse(BaseModel):
    full_name: str
    url: str | None

class UploadMultipleResponse(BaseModel):
    results: List[UploadResponse]

class RegisterResponse(BaseModel):
    id: int
    full_name: str
    slug: str
    faces_count: int

class PersonResponse(BaseModel):
    full_name: str
    slug: str
    created_at: str

class Token(BaseModel):
    access_token: str
    token_type: str

class User(BaseModel):
    id: int
    username: str

# -------------------- Утилиты --------------------
def get_db():
    return psycopg2.connect(DB_CONFIG)

def detect_faces(image: np.ndarray) -> list[tuple[int,int,int,int]]:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    return [(x,y,w,h) for (x,y,w,h) in faces]

def detect_faces_all(image: np.ndarray) -> list[tuple[int,int,int,int]]:
    return detect_faces(image)

def get_embedding(face_img: np.ndarray) -> np.ndarray:
    encodings = face_recognition.face_encodings(face_img)
    if not encodings:
        raise ValueError("No embedding generated")
    return encodings[0]

def search_database(embedding: np.ndarray, conn) -> tuple | None:
    cur = conn.cursor()
    cur.execute("""
        SELECT p.id, p.full_name, p.slug, e.embedding <-> %s::vector AS distance
        FROM face_embeddings e
        JOIN persons p ON p.id = e.person_id
        ORDER BY distance
        LIMIT 1
    """, (embedding.tolist(),))
    row = cur.fetchone()
    cur.close()
    if row and row[3] < 0.6:
        return row[0], row[1], row[2], row[3]
    return None

def add_person(embedding: np.ndarray, full_name: str, slug: str, conn) -> tuple:
    cur = conn.cursor()
    cur.execute("INSERT INTO persons (full_name, slug) VALUES (%s, %s) RETURNING id, created_at", (full_name, slug))
    person_id, created_at = cur.fetchone()
    cur.execute("INSERT INTO face_embeddings (person_id, embedding) VALUES (%s, %s)", (person_id, embedding.tolist()))
    conn.commit()
    cur.close()
    return person_id, full_name, slug, created_at

def process_multiple_faces(img: np.ndarray, conn) -> list[dict]:
    faces = detect_faces_all(img)
    if not faces:
        raise HTTPException(400, "No faces detected")
    results = []
    for x, y, w, h in faces:
        face_crop = img[y:y+h, x:x+w]
        embedding = get_embedding(face_crop)
        db_result = search_database(embedding, conn)
        if db_result:
            pid, full_name, slug, dist = db_result
            results.append({"full_name": full_name, "url": f"/persons/{slug}"})
        else:
            slug = str(uuid.uuid4())
            pid, full_name, slug, _ = add_person(embedding, "Неизвестный", slug, conn)
            results.append({"full_name": "Неизвестный", "url": f"/persons/{slug}"})
    return results

# -------------------- Безопасность --------------------
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_user_from_db(username: str) -> dict | None:
    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT id, username, hashed_password FROM users WHERE username = %s", (username,))
    user = cur.fetchone()
    cur.close()
    conn.close()
    return user

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(401, "Invalid authentication credentials")
        user = get_user_from_db(username)
        if user is None:
            raise HTTPException(401, "User not found")
        return User(id=user["id"], username=user["username"])
    except JWTError:
        raise HTTPException(401, "Invalid authentication credentials")

# -------------------- Старые эндпоинты (без изменений) --------------------
@app.post("/upload", response_model=UploadResponse)
async def upload_photo(file: UploadFile):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    contents = await file.read()
    try:
        img = face_recognition.load_image_file(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Invalid image file")
    faces = detect_faces(img)
    if not faces:
        raise HTTPException(400, "No faces detected")
    x, y, w, h = faces[0]
    face_crop = img[y:y+h, x:x+w]
    embedding = get_embedding(face_crop)
    conn = get_db()
    try:
        result = search_database(embedding, conn)
        if result:
            pid, full_name, slug, dist = result
            return UploadResponse(full_name=full_name, url=f"/persons/{slug}")
        slug = str(uuid.uuid4())
        pid, full_name, slug, _ = add_person(embedding, "Неизвестный", slug, conn)
        return UploadResponse(full_name="Неизвестный", url=f"/persons/{slug}")
    finally:
        conn.close()

@app.post("/upload-multiple", response_model=UploadMultipleResponse)
async def upload_multiple_photo(file: UploadFile):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    contents = await file.read()
    try:
        img = face_recognition.load_image_file(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Invalid image file")
    conn = get_db()
    try:
        res = process_multiple_faces(img, conn)
        return UploadMultipleResponse(results=res)
    finally:
        conn.close()

@app.post("/register", response_model=RegisterResponse)
async def register_face(photo: UploadFile, full_name: str = Form(...)):
    if not photo.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    contents = await photo.read()
    try:
        img = face_recognition.load_image_file(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Invalid image file")
    faces = detect_faces(img)
    if not faces:
        raise HTTPException(400, "No faces detected")
    x, y, w, h = faces[0]
    face_crop = img[y:y+h, x:x+w]
    embedding = get_embedding(face_crop)
    conn = get_db()
    try:
        slug = str(uuid.uuid4())
        pid, full_name, slug, _ = add_person(embedding, full_name, slug, conn)
        return RegisterResponse(id=pid, full_name=full_name, slug=slug, faces_count=1)
    finally:
        conn.close()

@app.get("/persons", response_model=List[PersonResponse])
def list_persons(search: Optional[str] = None):
    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    if search:
        cur.execute("SELECT full_name, slug, created_at::text FROM persons WHERE full_name ILIKE %s ORDER BY created_at DESC", (f"%{search}%",))
    else:
        cur.execute("SELECT full_name, slug, created_at::text FROM persons ORDER BY created_at DESC")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [PersonResponse(**r) for r in rows]

@app.get("/persons/{slug}", response_model=PersonResponse)
def get_person(slug: str):
    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT full_name, slug, created_at::text FROM persons WHERE slug = %s", (slug,))
    row = cur.fetchone()
    cur.close()
    conn.close()
    if not row:
        raise HTTPException(404, "Person not found")
    return PersonResponse(**row)

# -------------------- Фронтенд (расширенный) --------------------
@app.get("/", response_class=HTMLResponse)
def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# -------------------- Аутентификация --------------------
@app.post("/token", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = get_user_from_db(form_data.username)
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(401, "Incorrect username or password")
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}

# -------------------- Админ-панель --------------------
@app.get("/admin", response_class=HTMLResponse)
def admin_panel(current_user: User = Depends(get_current_user)):
    conn = get_db()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT full_name, slug, created_at::text FROM persons ORDER BY created_at DESC")
    persons = cur.fetchall()
    cur.close()
    conn.close()
    
    html = """
    <html>
    <head><title>Админ-панель</title></head>
    <body>
    <h1>Управление лицами</h1>
    <p>Пользователь: {username}</p>
    <table border="1">
    <tr><th>Имя</th><th>Slug</th><th>Создан</th><th>Действие</th></tr>
    """.format(username=current_user.username)
    for p in persons:
        html += f"""
        <tr>
            <td>{p['full_name']}</td>
            <td>{p['slug']}</td>
            <td>{p['created_at']}</td>
            <td>
                <button onclick="deletePerson('{p['slug']}')">Удалить</button>
            </td>
        </tr>"""
    html += """
    </table>
    <script>
    async function deletePerson(slug) {
        if (!confirm('Удалить запись ' + slug + '?')) return;
        const token = prompt('Введите токен доступа:');
        const resp = await fetch('/persons/' + slug, {
            method: 'DELETE',
            headers: { 'Authorization': 'Bearer ' + token }
        });
        if (resp.ok) {
            alert('Удалено');
            location.reload();
        } else {
            const err = await resp.json();
            alert('Ошибка: ' + err.detail);
        }
    }
    </script>
    </body>
    </html>
    """
    return html

@app.delete("/persons/{slug}")
def delete_person(slug: str, current_user: User = Depends(get_current_user)):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM persons WHERE slug = %s", (slug,))
    if cur.rowcount == 0:
        conn.close()
        raise HTTPException(404, "Person not found")
    conn.commit()
    conn.close()
    return {"deleted": slug}

# -------------------- Health Check и метрики --------------------
Instrumentator().instrument(app).expose(app)

@app.get("/health")
def health_check():
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.close()
        conn.close()
        return {"status": "ok", "db": "connected"}
    except Exception:
        return JSONResponse(status_code=503, content={"status": "error", "db": "disconnected"})
