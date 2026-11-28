<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Model;

class VisionEvent extends Model
{
    protected $guarded = [];

    protected $casts = ['occurred_at' => 'datetime'];
}
