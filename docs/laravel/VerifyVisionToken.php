<?php

namespace App\Http\Middleware;

use Closure;
use Illuminate\Http\Request;
use Symfony\Component\HttpFoundation\Response;

/** Static bearer token per deployment. Use Sanctum instead if you need per-device tokens. */
class VerifyVisionToken
{
    public function handle(Request $request, Closure $next): Response
    {
        $expected = (string) config('services.vision.token');
        $given = (string) $request->bearerToken();

        if ($expected === '' || ! hash_equals($expected, $given)) {
            return response()->json(['message' => 'Unauthorized'], 401);
        }

        return $next($request);
    }
}
