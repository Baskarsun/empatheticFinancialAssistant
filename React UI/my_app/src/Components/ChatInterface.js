import React, { useState, useEffect, useRef } from "react";
import "./ChatInterface.css";
import { Box } from "grommet";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import axios from "axios";
import { Logout, LinkNext } from "grommet-icons";

function ChatInterface() {
  const [inputText, setInputText] = useState("");
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  const user_id = localStorage.getItem("user_id");
  const session_id = localStorage.getItem("session_id");

  const [appName, setAppName] = useState("");
  const [userName, setUserName] = useState("");

  const toCamelCase = (name) => {
    if (!name) return "";
    return name.charAt(0).toUpperCase() + name.slice(1).toLowerCase();
  };

  useEffect(() => {
    const storedAppName = localStorage.getItem("app_name");
    const storedUserName = localStorage.getItem("user_name");

    if (storedAppName) setAppName(storedAppName);
    if (storedUserName) setUserName(toCamelCase(storedUserName));
  }, []);

  const getFormattedTime = () =>
    new Date().toLocaleString("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    });

  const handleLogout = () => {
    localStorage.clear();
    window.location.href = "/";
  };

  const handleSend = async () => {
    if (!inputText.trim()) return;

    const userMessage = {
      text: inputText,
      sender: "user",
      time: getFormattedTime(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputText("");
    setIsLoading(true);

    try {
      const response = await axios.post("http://127.0.0.1:8000/chat", {
        user_id: user_id,
        session_id: session_id,
        user_input: inputText,
      });

      const raw = response.data?.response || "⚠️ No content received.";
      const fixedMarkdown = raw
        .replace(/```json\s*{{/g, "```json\n{")
        .replace(/##\s?(.*?)##/g, "## $1")
        .replace(/#\s?(.*?)#/g, "# $1")
        .replace(/(\s)?#/, "\n#")
        .replace(/```[\w-]+\s*([\s\S]*?)\s*```/g, "$1")
        .replace(/\\n/g, "\n")
        .trim();

      const botMessage = {
        text: fixedMarkdown,
        sender: "bot",
        time: getFormattedTime(),
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (error) {
      const errorMsg = {
        text: "⚠️ Error connecting to server.",
        sender: "bot",
        time: getFormattedTime(),
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  };

  // Dedicated textarea key handler — expects an event
  const handleTextareaKeyDown = (e) => {
    // Enter submits, Shift+Enter makes a newline
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault(); // prevent newline
      handleSend();       // send message
    }
  };

  const chatEndRef = useRef(null);
  useEffect(() => {
    if (chatEndRef.current) {
      chatEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages]);

  const [userNameOnHover, setUserNameOnHover] = useState("dont-display-user-name");

  const onHoverLogoutButton = () => setUserNameOnHover("display-user-name");
  const onLeaveLogoutButton = () => setUserNameOnHover("dont-display-user-name");

  return (
    <div className="chat-wrapper">
      <Box
        height="10vh"
        width="100%"
        direction="row"
        align="center"
        pad={{ horizontal: "medium" }}
        background="#03045e"
      >
        <div
          style={{
            color: "white",
            fontSize: "22px",
            fontFamily: "calibri",
            letterSpacing: "2px",
          }}
        >
          <img src="buss_logo.svg" alt="bus-logo" style={{ height: "4vh", paddingTop: "10px" }} />
        </div>
        <Box style={{ marginLeft: "10px" }}>
          <div style={{ fontFamily: "calibri", letterSpacing: "3px", fontSize: "20px" }}>
            {appName}
          </div>
          <div
            style={{
              fontSize: "15px",
              fontFamily: "calibri",
              color: "darkgrey",
              letterSpacing: "1px",
            }}
          >
            Business Catalyst - AI for Business
          </div>

          <div
            width="90px"
            className="absolute top-4 right-4"
            style={{ display: "flex", alignItems: "center", gap: "10px" }}
            onMouseEnter={onHoverLogoutButton}
            onMouseLeave={onLeaveLogoutButton}
          >
            <span className={userNameOnHover}>{userName}</span>
            <Logout size="20px" style={{ cursor: "pointer" }} onClick={handleLogout} />
          </div>
        </Box>
      </Box>

      <Box>
        <div className="chat-body">
          <Box style={{ height: "69vh" }} className="message-wrapper">
            {messages.map((msg, idx) =>
              msg.sender === "user" ? (
                <div className="user-message" key={idx}>
                  <div className="user-text">{msg.text}</div>
                  <div className="timestamp">{msg.time}</div>
                  <img
                    style={{ marginRight: "10px" }}
                    src="/steeve_logo.png"
                    alt="User"
                    className="user-avatar"
                  />
                </div>
              ) : (
                <div className="bot-message" key={idx}>
                  <div className="bot-icon">
                    <img src="/bot_logo.png" alt="bot-logo" style={{ height: "22px" }} />
                  </div>
                  <div className="bot-content">
                    <div className="bot-text">
                      <div className="markdown-body">
                        <ReactMarkdown children={msg.text} remarkPlugins={[remarkGfm]} />
                      </div>
                    </div>
                    <div className="bottimestamp">{msg.time}</div>
                  </div>
                </div>
              )
            )}

            {isLoading && (
              <div className="bot-message loading">
                <div className="bot-icon">
                  <img src="/bot_logo.png" alt="bot-logo" style={{ height: "22px" }} />
                </div>
                <div>
                  <div className="bot-text loading-dots">
                    <span className="dots">...</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={chatEndRef} />
          </Box>

          {/* Input */}
          <div className="chat-input">
            <textarea
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={handleTextareaKeyDown}
              className="input-box"
              placeholder="Ask anything for financial guidance..."
            />
            <button className="send-button" onClick={handleSend} disabled={isLoading}>
              <LinkNext size="14px" color="white" />
            </button>
          </div>
        </div>
      </Box>

      <footer className="footer-text">Copyright © 2025 Tata Consultancy Services</footer>
    </div>
  );
}

export default ChatInterface;
