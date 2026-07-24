import 'package:camera/camera.dart';
import 'dart:async';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../models/gloss_event.dart';
import '../services/landmark_normalizer.dart';
import '../services/gloss_assembler.dart';
import '../services/tflite_predictor.dart';
import '../services/llm_translator.dart';

class SignInterpreterScreen extends StatefulWidget {
  const SignInterpreterScreen({super.key});

  @override
  State<SignInterpreterScreen> createState() => _SignInterpreterScreenState();
}

class _SignInterpreterScreenState extends State<SignInterpreterScreen> {
  final TFLitePredictor _predictor = TFLitePredictor();
  final GlossAssembler _assembler = GlossAssembler();
  final LLMTranslator _translator = LLMTranslator();


  CameraController? _cameraController;
  bool _isCameraInitialized = false;
  Timer? _loopTimer;
  bool _isProcessing = false;
  String? _cameraError;

  PredictionResult _currentPrediction = PredictionResult(
    label: 'NO_SIGN',
    confidence: 0.0,
    topKProbs: {},
  );

  List<String> _glossBuffer = [];
  String _translatedSentence = '';
  bool _isSigning = false;
  int _processedFrameCount = 0;

  @override
  void initState() {
    super.initState();
    _initInterpreter();
  }

  Future<void> _initInterpreter() async {
    await _predictor.loadModel();
    try {
      final cameras = await availableCameras();
      if (cameras.isNotEmpty) {
        _cameraController = CameraController(
          cameras.firstWhere(
            (c) => c.lensDirection == CameraLensDirection.front,
            orElse: () => cameras.first,
          ),
          ResolutionPreset.medium,
          enableAudio: false,
        );
        await _cameraController!.initialize();
        if (mounted) {
          setState(() {
            _isCameraInitialized = true;
          });
        }
      } else {
        setState(() {
          _cameraError = "No cameras detected on this device.";
        });
      }
    } catch (e) {
      print('[SignInterpreterScreen] Camera init: $e');
      setState(() {
        _cameraError = "Error: $e";
      });
    }
    _loopTimer = Timer.periodic(const Duration(milliseconds: 33), (_) => _onFrameProcessed());
  }

  void _onFrameProcessed() async {
    if (_isProcessing) return;
    _isProcessing = true;

    try {
      // Generate synthetic/simulated camera landmark frame for testing
      // final rawFrame = List<double>.generate(225, (i) => 0.1 + (i % 10) * 0.05);
      // final normalizedFrame = LandmarkNormalizer.normalizeFrame(rawFrame);

      // _predictor.addFrame(normalizedFrame);
      _processedFrameCount++; // Keep incrementing just to show the loop is running

      final prediction = _predictor.predict(threshold: 0.75);
      final event = _assembler.process(prediction.label, prediction.confidence);

      if (mounted) {
        setState(() {
          _currentPrediction = prediction;
          _isSigning = prediction.label != 'NO_SIGN';

          if (event.eventType == EventType.signCommitted) {
            _glossBuffer = event.buffer ?? [];
          }
        });
      }

      if (event.eventType == EventType.sentenceReady && event.gloss != null) {
        final english = await _translator.translateGlossToEnglish(event.gloss!);
        if (mounted) {
          setState(() {
            _translatedSentence = english;
            _glossBuffer = [];
          });
        }
      }
    } finally {
      _isProcessing = false;
    }
  }

  void _handleFlush() async {
    final event = _assembler.flush();
    if (event != null && event.gloss != null) {
      final english = await _translator.translateGlossToEnglish(event.gloss!);
      setState(() {
        _translatedSentence = english;
        _glossBuffer = [];
      });
    }
  }

  void _handleReset() {
    _assembler.reset();
    _predictor.clearBuffer();
    setState(() {
      _glossBuffer = [];
      _translatedSentence = '';
      _currentPrediction = PredictionResult(label: 'NO_SIGN', confidence: 0.0, topKProbs: {});
    });
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _loopTimer?.cancel();
    _predictor.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return Scaffold(
      
      appBar: AppBar(
        
        elevation: 0,
        title: Row(
          children: [
            const Icon(Icons.back_hand_rounded, color: Color(0xFF10B981)),
            const SizedBox(width: 10),
            Text(
              'SignLang Interpreter',
              style: GoogleFonts.plusJakartaSans(
                fontWeight: FontWeight.bold,
                fontSize: 20,
                color: Theme.of(context).colorScheme.onSurface,
              ),
            ),
          ],
        ),
        actions: [
          Container(
            margin: const EdgeInsets.only(right: 16),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            decoration: BoxDecoration(
              color: Theme.of(context).colorScheme.primary.withOpacity(0.15),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Theme.of(context).colorScheme.primary),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 8,
                  height: 8,
                  decoration: const BoxDecoration(
                    color: Color(0xFF10B981),
                    shape: BoxShape.circle,
                  ),
                ),
                const SizedBox(width: 6),
                Text(
                  'On-Device Active',
                  style: GoogleFonts.plusJakartaSans(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: Theme.of(context).colorScheme.primary,
                  ),
                ),
              ],
            ),
          )
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 800),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // Camera Preview Card
                Container(
                  height: 340,
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.surface,
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: Theme.of(context).colorScheme.outline, width: 1.5),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withOpacity(0.3),
                        blurRadius: 12,
                        offset: const Offset(0, 4),
                      )
                    ],
                  ),
                  child: Stack(
                    children: [
                      _isCameraInitialized && _cameraController != null
                          ? Positioned.fill(
                              child: ClipRRect(
                                borderRadius: BorderRadius.circular(16),
                                child: CameraPreview(_cameraController!),
                              ),
                            )
                          : Center(
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Icon(
                                    Icons.videocam_rounded,
                                    size: 56,
                                    color: Theme.of(context).colorScheme.onSurface.withOpacity(0.2),
                                  ),
                                  const SizedBox(height: 12),
                                  Text(
                                    _cameraError ?? 'Initializing Physical Camera...',
                                    textAlign: TextAlign.center,
                                    style: GoogleFonts.plusJakartaSans(
                                      color: _cameraError != null ? Colors.red : Theme.of(context).colorScheme.onSurfaceVariant,
                                      fontSize: 14,
                                    ),
                                  ),
                                  const SizedBox(height: 4),
                                  Text(
                                    'Frames Processed: $_processedFrameCount',
                                    style: GoogleFonts.plusJakartaSans(
                                      color: Theme.of(context).colorScheme.onSurfaceVariant,
                                      fontSize: 12,
                                    ),
                                  ),
                                ],
                              ),
                            ),

                      // Overlay Badge: Signing Status
                      Positioned(
                        top: 16,
                        left: 16,
                        child: AnimatedContainer(
                          duration: const Duration(milliseconds: 200),
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                          decoration: BoxDecoration(
                            color: _isSigning ? Theme.of(context).colorScheme.primaryContainer : Theme.of(context).colorScheme.outline,
                            borderRadius: BorderRadius.circular(20),
                          ),
                          child: Row(
                            children: [
                              Icon(
                                _isSigning ? Icons.front_hand_rounded : Icons.pause_circle_filled_rounded,
                                size: 14,
                                color: Theme.of(context).colorScheme.onSurface,
                              ),
                              const SizedBox(width: 6),
                              Text(
                                _isSigning ? 'Signing Detected' : 'Standby',
                                style: GoogleFonts.plusJakartaSans(
                                  fontSize: 12,
                                  fontWeight: FontWeight.bold,
                                  color: Theme.of(context).colorScheme.onSurface,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 20),

                // Control Actions Bar
                Row(
                  children: [
                    Expanded(
                      child: ElevatedButton.icon(
                        onPressed: _handleFlush,
                        icon: const Icon(Icons.check_circle_rounded, color: Colors.white),
                        label: Text(
                          'Done Signing',
                          style: GoogleFonts.plusJakartaSans(fontWeight: FontWeight.bold, fontSize: 15),
                        ),
                        style: ElevatedButton.styleFrom(
                          backgroundColor: Theme.of(context).colorScheme.primary,
                          padding: const EdgeInsets.symmetric(vertical: 14),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(10),
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: _handleReset,
                        icon: const Icon(Icons.refresh_rounded, color: Colors.white),
                        label: Text(
                          'Reset',
                          style: GoogleFonts.plusJakartaSans(fontWeight: FontWeight.bold, fontSize: 15, color: Colors.white),
                        ),
                        style: OutlinedButton.styleFrom(
                          side: const BorderSide(color: Color(0xFF475569)),
                          padding: const EdgeInsets.symmetric(vertical: 14),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(10),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),

                const SizedBox(height: 20),

                // Prediction Output Panel
                Container(
                  padding: const EdgeInsets.all(20),
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.surface,
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: Theme.of(context).colorScheme.outline),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'CURRENT PREDICTION',
                        style: GoogleFonts.plusJakartaSans(
                          fontSize: 11,
                          fontWeight: FontWeight.bold,
                          letterSpacing: 1.2,
                          color: Theme.of(context).colorScheme.onSurfaceVariant,
                        ),
                      ),
                      const SizedBox(height: 8),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Text(
                            _currentPrediction.label,
                            style: GoogleFonts.plusJakartaSans(
                              fontSize: 32,
                              fontWeight: FontWeight.w800,
                              color: _currentPrediction.label == 'NO_SIGN'
                                  ? Theme.of(context).colorScheme.onSurfaceVariant
                                  : Theme.of(context).colorScheme.primary,
                            ),
                          ),
                          Text(
                            '${(_currentPrediction.confidence * 100).toStringAsFixed(1)}%',
                            style: GoogleFonts.plusJakartaSans(
                              fontSize: 18,
                              fontWeight: FontWeight.w700,
                              color: Theme.of(context).colorScheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                      if (_currentPrediction.topKProbs.isNotEmpty) ...[
                        const SizedBox(height: 12),
                        Wrap(
                          spacing: 12,
                          runSpacing: 6,
                          children: _currentPrediction.topKProbs.entries.map((entry) {
                            return Text(
                              '${entry.key}: ${(entry.value * 100).toStringAsFixed(1)}%',
                              style: GoogleFonts.plusJakartaSans(
                                fontSize: 12,
                                color: Theme.of(context).colorScheme.onSurfaceVariant,
                              ),
                            );
                          }).toList(),
                        ),
                      ]
                    ],
                  ),
                ),

                if (_glossBuffer.isNotEmpty) ...[
                  const SizedBox(height: 16),
                  Container(
                    padding: const EdgeInsets.all(20),
                    decoration: BoxDecoration(
                      color: Theme.of(context).colorScheme.surface,
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: Theme.of(context).colorScheme.outline),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'GLOSS BUFFER',
                          style: GoogleFonts.plusJakartaSans(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            letterSpacing: 1.2,
                            color: Theme.of(context).colorScheme.onSurfaceVariant,
                          ),
                        ),
                        const SizedBox(height: 12),
                        Wrap(
                          spacing: 8,
                          runSpacing: 8,
                          children: _glossBuffer.map((sign) {
                            return Container(
                              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                              decoration: BoxDecoration(
                                color: Theme.of(context).colorScheme.outline,
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: Text(
                                sign,
                                style: GoogleFonts.plusJakartaSans(
                                  fontSize: 14,
                                  fontWeight: FontWeight.bold,
                                  color: Theme.of(context).colorScheme.onPrimaryContainer,
                                ),
                              ),
                            );
                          }).toList(),
                        ),
                      ],
                    ),
                  ),
                ],

                if (_translatedSentence.isNotEmpty) ...[
                  const SizedBox(height: 16),
                  Container(
                    padding: const EdgeInsets.all(20),
                    decoration: BoxDecoration(
                      color: Theme.of(context).colorScheme.surfaceVariant,
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: Theme.of(context).colorScheme.primary),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'ENGLISH TRANSLATION',
                          style: GoogleFonts.plusJakartaSans(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            letterSpacing: 1.2,
                            color: Theme.of(context).colorScheme.primary,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          _translatedSentence,
                          style: GoogleFonts.plusJakartaSans(
                            fontSize: 24,
                            fontWeight: FontWeight.bold,
                            color: Theme.of(context).colorScheme.primary,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}
