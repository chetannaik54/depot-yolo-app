<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    public function up(): void
    {
        Schema::create('vision_events', function (Blueprint $table) {
            $table->id();
            $table->string('event_uid')->unique();          // "<device>-<local id>": makes retries idempotent
            $table->string('device', 64)->index();
            $table->unsignedBigInteger('ts');                // device epoch milliseconds
            $table->timestamp('occurred_at')->index();
            $table->string('type', 32)->index();
            $table->integer('track_id')->nullable();
            $table->string('label', 64)->nullable()->index();
            $table->string('source', 128)->nullable()->index(); // line / zone / forklift
            $table->text('detail')->nullable();
            $table->integer('delta')->default(1);            // +/- for manual corrections
            $table->string('snapshot')->nullable();          // file name on the device
            $table->timestamps();
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('vision_events');
    }
};
