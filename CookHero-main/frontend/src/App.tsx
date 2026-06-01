import { useEffect, useState, useCallback, useRef } from 'react';
import type { ReactElement } from 'react';
import { BarChart3, BookOpen, Menu, LogOut, Utensils, ChevronDown } from 'lucide-react';
import { Navigate, Route, Routes, useLocation, useNavigate, useParams } from 'react-router-dom';
import { KnowledgePanel, Sidebar } from './components';
import { AgentChatWindow, AgentChatInput } from './components/agent';
import { useTheme, useAuth, useAgentContext } from './contexts';
import LoginPage from './pages/Login';
import RegisterPage from './pages/Register';
import EvaluationPage from './pages/Evaluation';
import LLMStatsPage from './pages/LLMStats';
import DietManagementPage from './pages/diet/DietManagement';

function ChatView() {
  const { id: urlSessionId } = useParams<{ id?: string }>();
  const navigate = useNavigate();
  const { token } = useAuth();
  const {
    messages,
    sessionId,
    isLoading,
    isStreaming,
    error,
    sendMessage,
    selectSession,
    stopGeneration,
  } = useAgentContext();
  const [suggestionText, setSuggestionText] = useState('');
  const [isToolSelectorOpen, setIsToolSelectorOpen] = useState(false);
  const initialSyncDone = useRef(false);

  useEffect(() => {
    if (urlSessionId && urlSessionId !== sessionId) {
      selectSession(urlSessionId);
    }
    initialSyncDone.current = true;
  }, [urlSessionId, sessionId, selectSession]);

  useEffect(() => {
    if (
      initialSyncDone.current &&
      sessionId &&
      !sessionId.startsWith('temp-') &&
      !urlSessionId
    ) {
      navigate(`/agent/${sessionId}`, { replace: true });
    }
  }, [sessionId, urlSessionId, navigate]);

  return (
    <>
      {error && (
        <div className="absolute top-4 left-4 right-4 z-10 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-600 dark:border-red-800 dark:bg-red-900/30 dark:text-red-400">
          {error}
        </div>
      )}

      <AgentChatWindow
        messages={messages}
        isLoading={isLoading}
        onSuggestionClick={setSuggestionText}
        error={error}
        isToolSelectorOpen={isToolSelectorOpen}
      />
      <div className="mx-auto w-full max-w-4xl p-4">
        <AgentChatInput
          onSend={sendMessage}
          onCancel={stopGeneration}
          disabled={isLoading}
          isStreaming={isStreaming}
          placeholder="Ask CookHero Agent to analyze, plan, or search..."
          externalValue={suggestionText}
          onExternalValueConsumed={() => setSuggestionText('')}
          token={token || undefined}
          onToolsOpenChange={setIsToolSelectorOpen}
        />
        <div className="mt-2 text-center text-xs text-gray-400">
          CookHero Agent can make mistakes. Consider checking important information.
        </div>
      </div>
    </>
  );
}

function MainLayout({ children }: { children: React.ReactNode }) {
  const { username, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const {
    sessionId,
    sessions,
    totalSessions,
    hasMoreSessions,
    selectSession,
    clearMessages,
    removeSession,
    loadMoreSessions,
    renameSession,
  } = useAgentContext();
  const { isDark, toggleTheme } = useTheme();
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isAnalyticsMenuOpen, setIsAnalyticsMenuOpen] = useState(false);
  const analyticsMenuRef = useRef<HTMLDivElement>(null);

  const isKnowledgeView = location.pathname.includes('/knowledge');
  const isEvaluationView = location.pathname.includes('/evaluation');
  const isLLMStatsView = location.pathname.includes('/llm-stats');
  const isDietView = location.pathname.includes('/diet');
  const isAnalyticsView = isEvaluationView || isLLMStatsView;
  const analyticsLabel = isEvaluationView ? '评估监控' : isLLMStatsView ? '模型统计' : '数据分析';

  const conversations = sessions.map((session) => ({
    id: session.id,
    title: session.title ?? undefined,
    created_at: session.created_at,
    updated_at: session.updated_at,
    message_count: session.message_count,
    last_message_preview: session.last_message_preview,
  }));

  useEffect(() => {
    setIsAnalyticsMenuOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (analyticsMenuRef.current && !analyticsMenuRef.current.contains(event.target as Node)) {
        setIsAnalyticsMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const goBackToChat = useCallback(() => {
    if (sessionId && !sessionId.startsWith('temp-')) {
      navigate(`/agent/${sessionId}`);
      return;
    }
    navigate('/agent');
  }, [sessionId, navigate]);

  const handleNewChat = useCallback(() => {
    clearMessages();
    navigate('/agent');
    if (window.innerWidth < 768) {
      setIsSidebarOpen(false);
    }
  }, [clearMessages, navigate]);

  const handleSelectConversation = useCallback((id: string) => {
    selectSession(id);
    navigate(`/agent/${id}`);
    if (window.innerWidth < 768) {
      setIsSidebarOpen(false);
    }
  }, [selectSession, navigate]);

  const handleLogout = useCallback(() => {
    logout();
    navigate('/login');
  }, [logout, navigate]);

  return (
    <div className="flex h-screen bg-white text-gray-900 transition-colors duration-200 dark:bg-gray-900 dark:text-gray-100">
      <Sidebar
        isOpen={isSidebarOpen}
        toggleSidebar={() => setIsSidebarOpen(!isSidebarOpen)}
        conversations={conversations}
        totalConversations={totalSessions}
        hasMoreConversations={hasMoreSessions}
        onLoadMoreConversations={loadMoreSessions}
        currentConversationId={sessionId || null}
        onSelectConversation={handleSelectConversation}
        onNewChat={handleNewChat}
        onDeleteConversation={removeSession}
        onRenameConversation={renameSession}
        isDark={isDark}
        toggleTheme={toggleTheme}
        isAgentMode
      />

      <div className="relative flex h-full flex-1 flex-col">
        <header className="z-50 flex h-14 items-center justify-between border-b border-gray-200 bg-white/80 px-4 backdrop-blur-sm dark:border-gray-800 dark:bg-gray-900/80">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setIsSidebarOpen(!isSidebarOpen)}
              className="rounded-lg p-2 -ml-2 text-gray-600 transition-colors hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
              title={isSidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
            >
              <Menu className="h-5 w-5" />
            </button>
          </div>
          <div className="flex items-center gap-1.5 overflow-visible text-xs text-gray-600 dark:text-gray-300 sm:gap-3">
            {!isKnowledgeView && !isEvaluationView && !isLLMStatsView && !isDietView && sessionId && (
              <span className="hidden truncate rounded bg-gray-100 px-2 py-1 font-mono dark:bg-gray-800 sm:inline" title={sessionId}>
                ID: {sessionId}
              </span>
            )}
            <button
              onClick={() => {
                if (isDietView) {
                  goBackToChat();
                } else {
                  navigate('/agent/diet');
                }
              }}
              className={`flex shrink-0 items-center gap-1 rounded-full border px-2 py-1 transition-colors sm:px-3 ${
                isDietView
                  ? 'border-green-400 bg-green-50 text-green-700 dark:border-green-600 dark:bg-green-900/30 dark:text-green-200'
                  : 'border-gray-200 text-gray-700 hover:bg-gray-100 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-800'
              }`}
            >
              <Utensils className="h-4 w-4" />
              <span className="hidden sm:inline">{isDietView ? '返回对话' : '饮食管理'}</span>
            </button>
            <button
              onClick={() => {
                if (isKnowledgeView) {
                  goBackToChat();
                } else {
                  navigate('/agent/knowledge');
                }
              }}
              className={`flex shrink-0 items-center gap-1 rounded-full border px-2 py-1 transition-colors sm:px-3 ${
                isKnowledgeView
                  ? 'border-blue-400 bg-blue-50 text-blue-700 dark:border-blue-600 dark:bg-blue-900/30 dark:text-blue-200'
                  : 'border-gray-200 text-gray-700 hover:bg-gray-100 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-800'
              }`}
            >
              <BookOpen className="h-4 w-4" />
              <span className="hidden sm:inline">{isKnowledgeView ? '返回对话' : '知识库'}</span>
            </button>
            <div ref={analyticsMenuRef} className="relative">
              <button
                onClick={() => setIsAnalyticsMenuOpen((prev) => !prev)}
                className={`flex shrink-0 items-center gap-1 rounded-full border px-2 py-1 transition-all duration-200 sm:px-3 ${
                  isAnalyticsView
                    ? 'border-orange-400 bg-orange-50 text-orange-700 dark:border-orange-600 dark:bg-orange-900/30 dark:text-orange-200'
                    : 'border-gray-200 text-gray-700 hover:border-orange-300 hover:bg-orange-50 dark:border-gray-700 dark:text-gray-200 dark:hover:border-orange-700 dark:hover:bg-orange-900/20'
                }`}
              >
                <BarChart3 className="h-4 w-4" />
                <span className="hidden sm:inline">{analyticsLabel}</span>
                <ChevronDown className="h-4 w-4" />
              </button>
              {isAnalyticsMenuOpen && (
                <div className="absolute right-0 z-50 mt-2 overflow-hidden rounded-xl border border-gray-200/60 bg-white/95 shadow-xl backdrop-blur-sm dark:border-gray-700/60 dark:bg-gray-900/95">
                  {isAnalyticsView && (
                    <button
                      onClick={(event) => {
                        event.stopPropagation();
                        setIsAnalyticsMenuOpen(false);
                        goBackToChat();
                      }}
                      className="flex w-full items-center gap-2 border-b border-gray-100/50 px-4 py-2.5 text-left text-sm text-gray-600 transition-all duration-200 hover:bg-gradient-to-r hover:from-orange-50 hover:to-orange-100/50 dark:border-gray-800/50 dark:text-gray-300 dark:hover:from-orange-900/30 dark:hover:to-orange-900/10"
                    >
                      返回对话
                    </button>
                  )}
                  <button
                    onClick={(event) => {
                      event.stopPropagation();
                      setIsAnalyticsMenuOpen(false);
                      navigate('/agent/evaluation');
                    }}
                    className={`flex w-full items-center gap-2.5 px-4 py-2.5 text-left text-sm transition-all duration-200 ${
                      isEvaluationView
                        ? 'bg-gradient-to-r from-orange-50 to-orange-100/50 font-medium text-orange-600 dark:from-orange-900/30 dark:to-orange-900/20 dark:text-orange-400'
                        : 'text-gray-700 hover:bg-gradient-to-r hover:from-orange-50 hover:to-orange-100/50 dark:text-gray-200 dark:hover:from-orange-900/30 dark:hover:to-orange-900/10'
                    }`}
                  >
                    评估监控
                  </button>
                  <button
                    onClick={(event) => {
                      event.stopPropagation();
                      setIsAnalyticsMenuOpen(false);
                      navigate('/agent/llm-stats');
                    }}
                    className={`flex w-full items-center gap-2.5 px-4 py-2.5 text-left text-sm transition-all duration-200 ${
                      isLLMStatsView
                        ? 'bg-gradient-to-r from-orange-50 to-orange-100/50 font-medium text-orange-600 dark:from-orange-900/30 dark:to-orange-900/20 dark:text-orange-400'
                        : 'text-gray-700 hover:bg-gradient-to-r hover:from-orange-50 hover:to-orange-100/50 dark:text-gray-200 dark:hover:from-orange-900/30 dark:hover:to-orange-900/10'
                    }`}
                  >
                    模型统计
                  </button>
                </div>
              )}
            </div>
            {username && (
              <div className="flex shrink-0 items-center gap-1 rounded-full bg-gray-100 px-2 py-1 dark:bg-gray-800 sm:gap-2 sm:px-3">
                <span className="hidden font-semibold sm:inline">{username}</span>
                <button
                  onClick={handleLogout}
                  className="flex items-center gap-1 text-gray-500 hover:text-gray-800 dark:hover:text-gray-100"
                  title="Log out"
                >
                  <LogOut className="h-4 w-4" />
                  <span className="hidden md:inline">Logout</span>
                </button>
              </div>
            )}
          </div>
        </header>

        <main className="relative flex flex-1 flex-col overflow-hidden bg-gradient-to-b from-white to-gray-50 dark:from-gray-900 dark:to-gray-950">
          {children}
        </main>
      </div>
    </div>
  );
}

function RequireAuth({ children }: { children: ReactElement }) {
  const { isAuthenticated, logout } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    const handleUnauthorized = () => {
      logout();
      navigate('/login', { replace: true });
    };

    window.addEventListener('auth-unauthorized', handleUnauthorized);
    return () => window.removeEventListener('auth-unauthorized', handleUnauthorized);
  }, [logout, navigate]);

  if (!isAuthenticated) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  return children;
}

function App() {
  return (
    <Routes>
      <Route
        path="/agent"
        element={
          <RequireAuth>
            <MainLayout>
              <ChatView />
            </MainLayout>
          </RequireAuth>
        }
      />
      <Route
        path="/agent/:id"
        element={
          <RequireAuth>
            <MainLayout>
              <ChatView />
            </MainLayout>
          </RequireAuth>
        }
      />
      <Route
        path="/agent/knowledge"
        element={
          <RequireAuth>
            <MainLayout>
              <KnowledgePanel />
            </MainLayout>
          </RequireAuth>
        }
      />
      <Route
        path="/agent/evaluation"
        element={
          <RequireAuth>
            <MainLayout>
              <EvaluationPage />
            </MainLayout>
          </RequireAuth>
        }
      />
      <Route
        path="/agent/llm-stats"
        element={
          <RequireAuth>
            <MainLayout>
              <LLMStatsPage />
            </MainLayout>
          </RequireAuth>
        }
      />
      <Route
        path="/agent/diet"
        element={
          <RequireAuth>
            <MainLayout>
              <DietManagementPage />
            </MainLayout>
          </RequireAuth>
        }
      />
      <Route path="/knowledge" element={<Navigate to="/agent/knowledge" replace />} />
      <Route path="/evaluation" element={<Navigate to="/agent/evaluation" replace />} />
      <Route path="/llm-stats" element={<Navigate to="/agent/llm-stats" replace />} />
      <Route path="/diet" element={<Navigate to="/agent/diet" replace />} />
      <Route path="/chat" element={<Navigate to="/agent" replace />} />
      <Route path="/chat/:id" element={<Navigate to="/agent" replace />} />
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route path="/" element={<Navigate to="/agent" replace />} />
      <Route path="*" element={<Navigate to="/agent" replace />} />
    </Routes>
  );
}

export default App;
