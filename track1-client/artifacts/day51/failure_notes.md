# Day 51 Bounded Failure & Diagnosis Log

## Case 1: Out-of-Bounds Stream Parameters
- **Status:** 422
- **Body:** `{"request_id":"req-97efef2af587","error_code":"VALIDATION_ERROR","message":"Invalid request payload: Input should be greater than or equal to 1"}`
- **In-flight after failure:** 0
- **Active tasks:** 0

## Case 2: Streaming Request While Service Unready
- **Status:** 503
- **Body:** `{"request_id":"req-979412325643","error_code":"SERVICE_UNREADY","message":"Model backend is not ready"}`
- **In-flight after failure:** 0
- **Active tasks:** 0
