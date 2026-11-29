require("dotenv").config();
const path = require("path");
const express = require("express");
const OpenAI = require("openai");

const app = express();
const PORT = process.env.PORT || 8787;

// Trust first proxy hop (e.g., Render / reverse proxies) so req.ip reflects client IP
app.set("trust proxy", 1);

// Cap incoming JSON size to protect memory and token quota
app.use(express.json({ limit: "150kb" }));

// Serve index.html and static assets from /public
app.use(express.static(path.join(__dirname, "public")));

const client = new OpenAI({
  apiKey: process.env.GROQ_API_KEY,
  baseURL: "https://api.groq.com/openai/v1",
});

const MODEL = process.env.GROQ_MODEL || "openai/gpt-oss-20b";

// Simple in-memory rate limiter (10 quizzes per 15 minutes per IP)
const RATE_WINDOW_MS = 15 * 60 * 1000;
const RATE_MAX = 10;
const hits = new Map();

function rateLimit(req, res, next) {
  const ip = req.ip || "unknown";
  const now = Date.now();
  const record = hits.get(ip) || { count: 0, resetAt: now + RATE_WINDOW_MS };

  if (now > record.resetAt) {
    record.count = 0;
    record.resetAt = now + RATE_WINDOW_MS;
  }

  record.count += 1;
  hits.set(ip, record);

  // Periodically prune expired entries so memory stays bounded
  if (hits.size > 500) {
    for (const [key, val] of hits.entries()) {
      if (now > val.resetAt) hits.delete(key);
    }
  }

  if (record.count > RATE_MAX) {
    return res.status(429).json({
      error:
        "Rate limit reached (10 quizzes per 15 minutes). Switch on Demo Mode to keep practicing offline.",
    });
  }

  next();
}

const QUIZ_SCHEMA = {
  name: "recalllab_quiz",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["title", "questions"],
    properties: {
      title: { type: "string" },
      questions: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: [
            "id",
            "type",
            "question",
            "options",
            "correctAnswer",
            "keywords",
            "explanation",
          ],
          properties: {
            id: { type: "string" },
            type: {
              type: "string",
              enum: ["mcq", "true_false", "short_answer"],
            },
            question: { type: "string" },
            options: {
              type: "array",
              items: { type: "string" },
            },
            correctAnswer: { type: "string" },
            keywords: {
              type: "array",
              items: { type: "string" },
            },
            explanation: { type: "string" },
          },
        },
      },
    },
  },
};

function normalizeQuestion(q, idx) {
  const type = ["mcq", "true_false", "short_answer"].includes(q.type)
    ? q.type
    : "mcq";
  const options = Array.isArray(q.options) ? q.options.map(String) : [];
  let correctAnswer = String(q.correctAnswer || "").trim();

  if (type === "true_false") {
    return {
      id: q.id || `q${idx + 1}`,
      type: "true_false",
      question: String(q.question || "").trim(),
      options: ["True", "False"],
      correctAnswer: /^true$/i.test(correctAnswer) ? "True" : "False",
      keywords: [],
      explanation: String(q.explanation || "").trim(),
    };
  }

  if (type === "mcq") {
    const matchedOption = options.find(
      (opt) => opt.trim().toLowerCase() === correctAnswer.toLowerCase()
    );
    if (matchedOption) {
      correctAnswer = matchedOption;
    }
    return {
      id: q.id || `q${idx + 1}`,
      type: "mcq",
      question: String(q.question || "").trim(),
      options,
      correctAnswer,
      keywords: [],
      explanation: String(q.explanation || "").trim(),
    };
  }

  return {
    id: q.id || `q${idx + 1}`,
    type: "short_answer",
    question: String(q.question || "").trim(),
    options: [],
    correctAnswer,
    keywords: Array.isArray(q.keywords)
      ? q.keywords.map(String).filter(Boolean).slice(0, 5)
      : [],
    explanation: String(q.explanation || "").trim(),
  };
}

app.get("/api/health", (req, res) => {
  res.json({ ok: true, model: MODEL });
});

app.post("/api/generate-quiz", rateLimit, async (req, res) => {
  try {
    if (!process.env.GROQ_API_KEY) {
      return res
        .status(500)
        .json({ error: "Server is missing GROQ_API_KEY." });
    }

    const { notes, count, mix, title } = req.body || {};
    if (typeof notes !== "string" || notes.trim().length < 100) {
      return res
        .status(400)
        .json({ error: "Please provide at least 100 characters of notes." });
    }

    const trimmedNotes = notes.trim().slice(0, 15000);
    const safeCount = [5, 10, 15].includes(Number(count)) ? Number(count) : 5;
    const safeMix = ["mixed", "mcq", "short"].includes(mix) ? mix : "mixed";
    const safeTitle =
      typeof title === "string" ? title.trim().slice(0, 120) : "";

    const completion = await client.chat.completions.create({
      model: MODEL,
      temperature: 0.3,
      max_tokens: 6500,
      response_format: {
        type: "json_schema",
        json_schema: QUIZ_SCHEMA,
      },
      messages: [
        {
          role: "system",
          content:
            "You are RecallLab, an academic study assistant. Generate accurate, grounded quiz questions strictly from the provided study notes. " +
            "For mcq, provide 4 distinct options and set correctAnswer to the exact matching option text. " +
            'For true_false, set options to ["True", "False"] and correctAnswer to "True" or "False". ' +
            "For short_answer, set options to [] and provide 3 to 5 concise keywords.",
        },
        {
          role: "user",
          content:
            `Title: ${safeTitle || "Generate a concise study quiz title"}\n` +
            `Question count: ${safeCount}\n` +
            `Mix: ${safeMix}\n\n` +
            `Study Notes:\n${trimmedNotes}`,
        },
      ],
    });

    const raw = completion.choices?.[0]?.message?.content;
    if (!raw) {
      return res.status(502).json({ error: "Empty response from model." });
    }

    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (e) {
      return res
        .status(502)
        .json({ error: "Model returned invalid JSON. Please try again." });
    }

    if (!Array.isArray(parsed.questions) || !parsed.questions.length) {
      return res
        .status(502)
        .json({ error: "Model returned no questions. Please try again." });
    }

    const questions = parsed.questions
      .map(normalizeQuestion)
      .filter((q) => q.question && q.correctAnswer);

    if (!questions.length) {
      return res
        .status(502)
        .json({ error: "Generated questions were incomplete. Please try again." });
    }

    return res.json({
      title: (parsed.title && parsed.title.trim()) || safeTitle || "RecallLab Quiz",
      questions,
    });
  } catch (err) {
    console.error("Quiz generation error:", err);
    return res
      .status(500)
      .json({ error: err.message || "Failed to generate quiz." });
  }
});

// Express 5 wildcard catch-all to serve index.html for frontend routes
app.get("/{*splat}", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "index.html"));
});

app.listen(PORT, () => {
  console.log(`RecallLab server listening on http://localhost:${PORT} (${MODEL})`);
});