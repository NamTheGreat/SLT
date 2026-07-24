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
      themeMode: ThemeMode.light,
      theme: ThemeData(
        brightness: Brightness.light,
        scaffoldBackgroundColor: const Color(0xFFF8F9FF),
        primaryColor: const Color(0xFF004AC6),
        colorScheme: const ColorScheme.light(
          primary: Color(0xFF004AC6),
          primaryContainer: Color(0xFF2563EB),
          secondary: Color(0xFF855300),
          surface: Color(0xFFF8F9FF),
        ),
        fontFamily: GoogleFonts.plusJakartaSans().fontFamily,
        useMaterial3: true,
      ),
      home: const SignInterpreterScreen(),
    );
  }
}
