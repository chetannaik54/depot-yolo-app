plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.depot.yolo"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.depot.yolo"
        minSdk = 24
        targetSdk = 34
        // CI passes its run number, so every build is newer than the last one.
        versionCode = System.getenv("APP_VERSION_CODE")?.toIntOrNull() ?: 1
        versionName = "1.0.$versionCode"
        // Real tablets and phones are ARM; leaving out the emulator (x86) libraries keeps updates smaller.
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
    }
    // One permanent key (GitHub secret SIGNING_KEY) lets new builds install over old ones. Without it, for
    // example on a developer's PC, the machine's own debug key is used.
    System.getenv("SIGNING_KEYSTORE")?.let { path ->
        signingConfigs.getByName("debug") {
            storeFile = file(path)
            storeType = "PKCS12"
            storePassword = "depot-yolo"     // the keystore file itself is the secret
            keyAlias = "depot"
            keyPassword = "depot-yolo"
        }
    }
    buildFeatures { viewBinding = true }
    androidResources { noCompress += "tflite" }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    val camerax = "1.3.4"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")

    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
    // Required at runtime by GpuDelegate in TFLite 2.16 (else NoClassDefFoundError -> CPU fallback).
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")

    // Number plates: on-device text recognition with the model bundled in the APK (no download).
    implementation("com.google.mlkit:text-recognition:16.0.1")

    testImplementation("junit:junit:4.13.2")
}
