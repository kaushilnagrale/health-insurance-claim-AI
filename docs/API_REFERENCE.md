# API Reference

Base URL: `http://localhost:8000`

## Health

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| GET | `/health` | Health check with model status |

## Claims

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/claims/process` | Process claim through full AI pipeline |
| GET | `/api/v1/claims/{id}/score` | Get cached scores for a claim |

### POST /api/v1/claims/process

**Request:**
```json
{
  "claim_id": "CLM00000001",
  "member_id": "M000001",
  "provider_id": "P00001",
  "claim_date": "2024-01-15",
  "icd_code": "J06.9",
  "cpt_code": "99213",
  "billed_amount": 150.00,
  "in_network": true,
  "member_age": 45,
  "plan_type": "PPO"
}
```

**Response:**
```json
{
  "claim_id": "CLM00000001",
  "fraud": {"fraud_score": 0.12, "fraud_flag": false, "risk_level": "low"},
  "priority": {"priority_level": "MEDIUM", "confidence": 0.87},
  "summary": "45-year-old PPO member presenting for office visit...",
  "processed_at": "2024-01-15T10:30:00"
}
```

## Chat

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/chat` | Send message to RAG chatbot |
| WS | `/api/v1/chat/ws` | WebSocket real-time chat |

### POST /api/v1/chat

**Request:**
```json
{
  "message": "Does my PPO plan cover MRI?",
  "mode": "member",
  "claim_id": null
}
```

## Predictions

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/predictions/churn/{member_id}` | Churn prediction |
| POST | `/api/v1/predictions/explain/{claim_id}` | SHAP explanation |

## Analytics

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/analytics/dashboard` | Dashboard aggregated metrics |
