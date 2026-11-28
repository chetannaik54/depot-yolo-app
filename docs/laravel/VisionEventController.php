<?php

namespace App\Http\Controllers\Api;

use App\Http\Controllers\Controller;
use App\Models\VisionEvent;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Carbon;
use Illuminate\Support\Facades\DB;

class VisionEventController extends Controller
{
    /** Receives a batch from the Android app. Idempotent on event_uid, so retries are safe. */
    public function store(Request $request): JsonResponse
    {
        $data = $request->validate([
            'device'              => ['required', 'string', 'max:64'],
            'events'              => ['required', 'array', 'max:500'],
            'events.*.event_uid'  => ['required', 'string', 'max:128'],
            'events.*.ts'         => ['required', 'integer'],
            'events.*.type'       => ['required', 'string', 'max:32'],
            'events.*.track_id'   => ['nullable', 'integer'],
            'events.*.label'      => ['nullable', 'string', 'max:64'],
            'events.*.source'     => ['nullable', 'string', 'max:128'],
            'events.*.detail'     => ['nullable', 'string'],
            'events.*.delta'      => ['nullable', 'integer'],
            'events.*.snapshot'   => ['nullable', 'string', 'max:255'],
        ]);

        $now = now();
        $rows = collect($data['events'])->map(fn ($e) => [
            'event_uid'   => $e['event_uid'],
            'device'      => $data['device'],
            'ts'          => $e['ts'],
            'occurred_at' => Carbon::createFromTimestampMs($e['ts']),
            'type'        => $e['type'],
            'track_id'    => $e['track_id'] ?? null,
            'label'       => $e['label'] ?? null,
            'source'      => $e['source'] ?? null,
            'detail'      => $e['detail'] ?? null,
            'delta'       => $e['delta'] ?? 1,
            'snapshot'    => $e['snapshot'] ?? null,
            'created_at'  => $now,
            'updated_at'  => $now,
        ])->all();

        VisionEvent::upsert($rows, ['event_uid'], ['type', 'label', 'source', 'detail', 'delta', 'snapshot', 'updated_at']);

        return response()->json(['received' => count($rows)], 201);
    }

    /** Filterable event list: ?device=&type=&label=&from=&to= */
    public function index(Request $request): JsonResponse
    {
        $q = VisionEvent::query()->orderByDesc('occurred_at');
        foreach (['device', 'type', 'label', 'source'] as $f) {
            if ($request->filled($f)) {
                $q->where($f, $request->string($f));
            }
        }
        if ($request->filled('from')) {
            $q->where('occurred_at', '>=', Carbon::parse($request->string('from')));
        }
        if ($request->filled('to')) {
            $q->where('occurred_at', '<=', Carbon::parse($request->string('to')));
        }

        return response()->json($q->paginate(100));
    }

    /** Running totals per line / class / direction (crossings + manual corrections). */
    public function counts(Request $request): JsonResponse
    {
        $q = VisionEvent::query()
            ->whereIn('type', ['LINE_CROSS', 'MANUAL'])
            ->select('device', 'source as line', 'label', DB::raw('detail as direction'), DB::raw('SUM(delta) as total'))
            ->groupBy('device', 'source', 'label', 'detail');

        if ($request->filled('device')) {
            $q->where('device', $request->string('device'));
        }
        if ($request->filled('from')) {
            $q->where('occurred_at', '>=', Carbon::parse($request->string('from')));
        }

        return response()->json($q->get());
    }
}
