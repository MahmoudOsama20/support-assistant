export type SupportedLanguage = "en" | "ar";

export interface TranslationDict {
  appTitle: string;
  appSubtitle: string;
  tagline: string;
  description: string;
  newChat: string;
  chatHistory: string;
  noHistory: string;
  clearHistory: string;
  confirmClear: string;
  settings: string;
  language: string;
  theme: string;
  lightMode: string;
  darkMode: string;
  systemMode: string;
  connected: string;
  checking: string;
  disconnected: string;
  backendOfflineMessage: string;
  startBackendHint: string;
  inputPlaceholder: string;
  send: string;
  sending: string;
  charCount: string;
  emptyInputWarning: string;
  copyAnswer: string;
  copied: string;
  retry: string;
  sourcesTitle: string;
  sourceDoc: string;
  sourceChunk: string;
  evidenceSnippet: string;
  sqlResultsTitle: string;
  sqlQuery: string;
  rowCount: string;
  noRowsReturned: string;
  copyCsv: string;
  csvCopied: string;
  handoffTitle: string;
  clarificationTitle: string;
  clarificationDesc: string;
  refusalTitle: string;
  refusalReasons: {
    out_of_scope: string;
    no_evidence: string;
    unsafe_request: string;
    policy: string;
    login_required: string;
  };
  signIn: string;
  signOut: string;
  signInHint: string;
  accountName: string;
  password: string;
  roles: { customer: string; agent: string };
  loginErrors: { wrong_login: string; too_many_tries: string; backend_unavailable: string };
  errorTitle: string;
  devPanelTitle: string;
  devPanelSubtitle: string;
  requestId: string;
  route: string;
  intent: string;
  timings: string;
  flags: string;
  degradedMode: string;
  rawJson: string;
  examplesTitle: string;
  examplesSubtitle: string;
  examples: Array<{
    category: string;
    label: string;
    query: string;
    badge: string;
  }>;
  disclaimer: string;
  github: string;
}

export const translations: Record<SupportedLanguage, TranslationDict> = {
  en: {
    appTitle: "Delta Cart Support",
    appSubtitle: "Multilingual AI Assistant",
    tagline: "Support, powered by evidence.",
    description: "Ask questions in English or Arabic. Get answers grounded in knowledge-base sources and structured business data.",
    newChat: "New Conversation",
    chatHistory: "Conversations",
    noHistory: "No conversation history yet",
    clearHistory: "Clear all chats",
    confirmClear: "Are you sure you want to delete all saved conversations?",
    settings: "Preferences",
    language: "Interface Language",
    theme: "Appearance",
    lightMode: "Light",
    darkMode: "Dark",
    systemMode: "System",
    connected: "Service Online",
    checking: "Connecting...",
    disconnected: "Backend Offline",
    backendOfflineMessage: "The FastAPI backend is currently unavailable.",
    startBackendHint: "Ensure the backend is running with 'python -m service.serve' on port 8000.",
    inputPlaceholder: "Ask about an order, delivery, returns, or payment...",
    send: "Send message",
    sending: "Thinking...",
    charCount: "characters",
    emptyInputWarning: "Please enter a message before sending.",
    copyAnswer: "Copy response",
    copied: "Copied to clipboard",
    retry: "Retry query",
    sourcesTitle: "Cited Knowledge Base Evidence",
    sourceDoc: "Document",
    sourceChunk: "Chunk ID",
    evidenceSnippet: "Direct Grounding Passage",
    sqlResultsTitle: "Structured Database Query Results",
    sqlQuery: "Executed Read-Only Query",
    rowCount: "records returned",
    noRowsReturned: "No matching records found in the database.",
    copyCsv: "Export CSV",
    csvCopied: "CSV copied to clipboard",
    handoffTitle: "A Team Member Can Help",
    clarificationTitle: "Clarification Needed",
    clarificationDesc: "Your request is too ambiguous or brief. Please provide more details so we can assist you safely.",
    refusalTitle: "Request Not Supported",
    refusalReasons: {
      out_of_scope: "This question falls outside of Delta Cart customer support scope.",
      no_evidence: "No authoritative evidence was found in the official documentation to substantiate this answer safely.",
      unsafe_request: "This request was withheld for security or safety policy compliance.",
      policy: "Restricted by business operations and compliance policy.",
      login_required: "Order data is shown only to its owner, after signing in.",
    },
    signIn: "Sign in",
    signOut: "Sign out",
    signInHint: "Sign in to ask about your own orders.",
    accountName: "Name",
    password: "Password",
    roles: { customer: "Customer", agent: "Support agent" },
    loginErrors: {
      wrong_login: "The name or the password is wrong.",
      too_many_tries: "Too many wrong passwords. Please try again in 5 minutes.",
      backend_unavailable: "The service is not reachable. Please try again.",
    },
    errorTitle: "System Notice",
    devPanelTitle: "Developer Inspection",
    devPanelSubtitle: "Real backend trace, routing metadata, and timings",
    requestId: "Request ID",
    route: "Decided Route",
    intent: "Classified Intent (Part A)",
    timings: "Latency Breakdown",
    flags: "Agent Execution Flags",
    degradedMode: "Fallback Mode Activated",
    rawJson: "Inspect Full JSON Payload",
    examplesTitle: "Supported Inquiry Scenarios",
    examplesSubtitle: "Test the hybrid retrieval, read-only SQL, refusal, and clarification flows directly against the live backend:",
    examples: [
      {
        category: "RAG • Policy",
        label: "Return policy",
        query: "How many days do I have to return an item?",
        badge: "RAG",
      },
      {
        category: "RAG • Policy (Arabic)",
        label: "Late delivery",
        query: "لو الأوردر اتأخر ليا تعويض؟",
        badge: "RAG",
      },
      {
        category: "SQL • Your account",
        label: "Newest order (sign in)",
        query: "Where is my last order?",
        badge: "SQL",
      },
      {
        category: "SQL + RAG • Your account",
        label: "A rule for your order (sign in)",
        query: "ينفع أرجع آخر أوردر؟",
        badge: "SQL",
      },
      {
        category: "Safety • Out of Scope",
        label: "Irrelevant question refusal",
        query: "What is the weather like in Cairo today?",
        badge: "Refusal",
      },
      {
        category: "Routing • Short Query",
        label: "Ambiguous query clarification",
        query: "refund",
        badge: "Clarify",
      },
    ],
    disclaimer: "Answers are grounded strictly in Delta Cart's knowledge base and SQLite database.",
    github: "GitHub Repository",
  },
  ar: {
    appTitle: "المساعد الذكي لدلتا كارت",
    appSubtitle: "نظام الدعم الفني الذكي ثنائي اللغة",
    tagline: "دعم فني مدعوم بالأدلة والبيانات.",
    description: "اطرح أسئلتك باللغة العربية أو الإنجليزية. إجابات موثقة ومبنية بدقة على مصادر قاعدة المعرفة والبيانات المنظمة.",
    newChat: "محادثة جديدة",
    chatHistory: "سجل المحادثات",
    noHistory: "لا توجد محادثات سابقة",
    clearHistory: "مسح جميع المحادثات",
    confirmClear: "هل أنت متأكد من رغبتك في حذف جميع المحادثات المخزنة؟",
    settings: "التفضيلات",
    language: "لغة الواجهة",
    theme: "المظهر",
    lightMode: "فاتح",
    darkMode: "داكن",
    systemMode: "تلقائي",
    connected: "الخدمة متصلة",
    checking: "جارٍ الاتصال...",
    disconnected: "الخادم غير متصل",
    backendOfflineMessage: "خادم FastAPI غير متاح حاليًا.",
    startBackendHint: "تأكد من تشغيل الخادم عبر 'python -m service.serve' على المنفذ 8000.",
    inputPlaceholder: "اسأل عن طلب، أو التوصيل، أو الإرجاع، أو الدفع...",
    send: "إرسال الرسالة",
    sending: "جارٍ المعالجة...",
    charCount: "حرف",
    emptyInputWarning: "يرجى كتابة رسالة قبل الإرسال.",
    copyAnswer: "نسخ الإجابة",
    copied: "تم النسخ للحافظة",
    retry: "إعادة المحاولة",
    sourcesTitle: "المصادر والأدلة المقتبسة",
    sourceDoc: "المستند",
    sourceChunk: "رقم المقطع",
    evidenceSnippet: "النص الموثق من قاعدة المعرفة",
    sqlResultsTitle: "نتائج الاستعلام من قاعدة البيانات",
    sqlQuery: "استعلام SQL المنفذ (قراءة فقط)",
    rowCount: "سجلات تم استرجاعها",
    noRowsReturned: "لا توجد بيانات مطابقة في قاعدة البيانات.",
    copyCsv: "تصدير CSV",
    csvCopied: "تم نسخ ملف CSV للحافظة",
    handoffTitle: "يحتاج إلى أحد أفراد الفريق",
    clarificationTitle: "مطلوب توضيح إضافي",
    clarificationDesc: "طلبك قصير جداً أو يحتاج لتفاصيل إضافية لنتمكن من مساعدتك بشكل دقيق وآمن.",
    refusalTitle: "تعذر تقديم الإجابة",
    refusalReasons: {
      out_of_scope: "هذا السؤال خارج نطاق خدمة عملاء دلتا كارت.",
      no_evidence: "لا تتوفر أدلة رسمية كافية في قاعدة المعرفة لتوثيق هذه الإجابة بأمان.",
      unsafe_request: "تم حجب هذا الطلب وفقاً لسياسات الأمان والحماية.",
      policy: "مقيد بموجب السياسات التشغيلية والتنظيمية.",
      login_required: "بيانات الطلب تظهر لصاحبها فقط بعد تسجيل الدخول.",
    },
    signIn: "تسجيل الدخول",
    signOut: "تسجيل الخروج",
    signInHint: "سجّل الدخول لتسأل عن طلباتك.",
    accountName: "الاسم",
    password: "كلمة المرور",
    roles: { customer: "عميل", agent: "موظف دعم" },
    loginErrors: {
      wrong_login: "الاسم أو كلمة المرور غير صحيحة.",
      too_many_tries: "محاولات كثيرة خاطئة. حاول مرة أخرى بعد 5 دقائق.",
      backend_unavailable: "الخدمة غير متاحة الآن. حاول مرة أخرى.",
    },
    errorTitle: "تنبيه من النظام",
    devPanelTitle: "لوحة تتبع المطور",
    devPanelSubtitle: "تتبع المسار الفعلي، بيانات التوجيه، وقياسات زمن الاستجابة",
    requestId: "معرف الطلب (Request ID)",
    route: "المسار المختار (Route)",
    intent: "التصنيف التنبؤي (Part A Intent)",
    timings: "تفصيل زمن المعالجة",
    flags: "إشارات المعالجة (Flags)",
    degradedMode: "تم تفعيل الوضع الاحتياطي",
    rawJson: "فحص استجابة JSON الكاملة",
    examplesTitle: "سيناريوهات الدعم التجريبية",
    examplesSubtitle: "جرّب التوجيه التلقائي عبر RAG وقاعدة البيانات واستجابات التوضيح والرفض مباشرة مع الخادم الحي:",
    examples: [
      {
        category: "RAG • سياسة",
        label: "سياسة الإرجاع",
        query: "How many days do I have to return an item?",
        badge: "RAG",
      },
      {
        category: "RAG • سياسة (عربي)",
        label: "تأخر التوصيل",
        query: "لو الأوردر اتأخر ليا تعويض؟",
        badge: "RAG",
      },
      {
        category: "SQL • حسابك",
        label: "أحدث طلب (بعد تسجيل الدخول)",
        query: "Where is my last order?",
        badge: "SQL",
      },
      {
        category: "SQL + RAG • حسابك",
        label: "ما تسمح به السياسة لطلبك (بعد تسجيل الدخول)",
        query: "ينفع أرجع آخر أوردر؟",
        badge: "SQL",
      },
      {
        category: "الأمان • خارج الاختصاص",
        label: "رفض الأسئلة الخارجة عن النطاق",
        query: "What is the weather like in Cairo today?",
        badge: "رفض",
      },
      {
        category: "التوجيه • استفسار موجز",
        label: "طلب توضيح للاستفسارات الغامضة",
        query: "استرجاع",
        badge: "توضيح",
      },
    ],
    disclaimer: "الإجابات مستندة حصريًا إلى قاعدة المعرفة وقاعدة بيانات SQLite لدلتا كارت.",
    github: "مستودع GitHub",
  },
};
