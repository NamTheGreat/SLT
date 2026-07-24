import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import 'ui/sign_interpreter_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const SignLangApp());
}

class SignLangApp extends StatelessWidget {
  const SignLangApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Sign Language Interpreter',
      debugShowCheckedModeBanner: false,
      themeMode: ThemeMode.dark,
      darkTheme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0F172A),
        primaryColor: const Color(0xFF10B981),
        fontFamily: GoogleFonts.inter().fontFamily,
        useMaterial3: true,
      ),
      home: const SignInterpreterScreen(),
    );
  }
}
