# Laravel receiver for Depot YOLO events

Minimal API that the Android app syncs its local event log to. The app is offline-first:
events stay in SQLite and are retried until this API returns 2xx, so duplicates are possible
and the API is **idempotent on `event_uid`** (`<device name>-<local id>`).

> Not run end-to-end in this repo (no Laravel project here). Treat it as a starting point and
> add it to your existing Intelli Depot app.

## Install

1. Copy `2025_01_01_000000_create_vision_events_table.php` to `database/migrations/` and run `php artisan migrate`.
2. Copy `VisionEvent.php` to `app/Models/`, `VisionEventController.php` to `app/Http/Controllers/Api/`,
   `VerifyVisionToken.php` to `app/Http/Middleware/`.
3. `config/services.php`: `'vision' => ['token' => env('VISION_API_TOKEN')],` and set `VISION_API_TOKEN` in `.env`.
4. Register the middleware alias (Laravel 11, `bootstrap/app.php`):
   ```php
   ->withMiddleware(function (Middleware $middleware) {
       $middleware->alias(['vision.token' => \App\Http\Middleware\VerifyVisionToken::class]);
   })
   ```
5. `routes/api.php`:
   ```php
   use App\Http\Controllers\Api\VisionEventController;

   Route::middleware('vision.token')->prefix('vision')->group(function () {
       Route::post('events', [VisionEventController::class, 'store']);
       Route::get('events', [VisionEventController::class, 'index']);
       Route::get('counts', [VisionEventController::class, 'counts']);
   });
   ```

## App settings

Settings → **Server URL** `https://your-host/api/vision/events`, **API token** = `VISION_API_TOKEN`.
Use HTTPS outside a trusted LAN (the app allows plain HTTP only so on-prem servers work).

## Payload

```json
{
  "device": "tablet-1",
  "events": [
    {"event_uid": "tablet-1-42", "ts": 1764359000000, "type": "LINE_CROSS", "track_id": 7,
     "label": "bag", "source": "Truck gate", "detail": "OUT", "delta": 1, "snapshot": "1764359000000_LINE_CROSS.jpg"}
  ]
}
```

Event types: `LINE_CROSS` (detail IN/OUT), `ZONE_ENTER`, `ZONE_EXIT`, `RESTRICTED_ALERT`, `DWELL_ALERT`,
`SESSION_START`, `SESSION_END` (duration + items in/out), `FORKLIFT_IDLE`, `PICKUP`, `DROP`,
`UNEXPECTED_MOVE`, `UNACCOUNTED`, `PLATE_READ` (detail = plate, e.g. `KA01AB1234`), `MANUAL` (count correction, signed `delta`).

The live camera program on a PC (`training/live.py`) sends the same format, without `MANUAL`, and adds: `FORKLIFT_NEAR`, `BLOCKED_ALERT`,
`LOADING_MISMATCH` (count differs from the order), `CAMERA_OFFLINE`, `CAMERA_DARK`, `CAMERA_COVERED`, `CAMERA_MOVED`,
`CAMERA_FROZEN` and `CAMERA_OK`. Its `source` starts with the camera name, e.g. `Gate: Line 1`. Put its address and token in `cameras/settings.txt`.

Snapshots are **not** uploaded yet (only the file name); add a multipart endpoint if you need the images centrally.
