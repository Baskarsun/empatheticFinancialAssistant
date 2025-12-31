import React, { useState, useEffect } from "react";
import "./Login.css";
import { Box } from "grommet";
import { useNavigate } from "react-router-dom";
import usersData from "./users.json";
import { v4 as uuidv4 } from 'uuid';
import axios from "axios";

// const users = [
//   { user_name: "steeve", password: "steeve123", user_id: "user_01", session_id: "sess_101" },
//   { user_name: "bob",    password: "bob456",    user_id: "user_02", session_id: "sess_102" },
//   { user_name: "john",   password: "john789",   user_id: "user_03", session_id: "sess_103" }
// ];

function LoginPage() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [appName, setAppName] = useState("");

  const navigate = useNavigate();

  useEffect(() => {
    axios.get("http://127.0.0.1:8000/get_app_details")
      .then((response) => {
        setAppName(response.data.app_name);
        localStorage.setItem("app_name", response.data.app_name); // optional
      })
      .catch((error) => {
        console.error("Failed to fetch app name:", error);
      });
  }, []);

  const handleLogin = async (event) => {
    event?.preventDefault();

    const sessionId = uuidv4();
    localStorage.setItem("session_id", sessionId);

    const matchedUser = usersData.find(
      (user) => user.user_name === username && user.password === password
    );

    if (matchedUser) {
      localStorage.setItem("user_id", matchedUser.user_id);
      localStorage.setItem("user_name", matchedUser.user_name);

      try {
        const response = await fetch("http://127.0.0.1:8000/get_app_details");
        const data = await response.json();
        localStorage.setItem("app_name", data.app_name);
      } catch (error) {
        console.error("Failed to fetch app details:", error);
        localStorage.setItem("app_name", "");
      }

      navigate("/ChatInterface");
    } else {
      alert("Invalid username or password");
    }
  };

  return (
    <div className="login-background">
      <Box width="90px" className="absolute top-4 right-4">
        <img src="/tcs_logo.svg" alt="TCS Logo" className="w-full h-auto" />
      </Box>

      <div className="header-section">
        <div>
          <Box direction="row" style={{ justifyContent: "center", textAlign: "center" }}>
            <img src="/buss_logo.svg" style={{ width: "30px", marginRight: "15px" }} alt="bus-log" />
            <p style={{ fontSize: "27px", fontFamily: "calibri", letterSpacing: "3px", color: "#ECF1FC", textAlign: "center", justifyContent: "center" }}>
              {appName}
            </p>
          </Box>
          <p style={{ color: "#B2D9FC", fontFamily: "calibri", fontSize: "15px", letterSpacing: "3px" }}>
            Business Catalyst - Ai For Bussiness
          </p>
        </div>
      </div>

      <div className="login-container">
        <p style={{ color: "#3c3737", textAlign: "center", fontFamily: "calibri", fontSize: "23px" }}>
          Login to Your Account
        </p>
        <form onSubmit={handleLogin}>
          <label>User Name</label>
          <input
            placeholder="Username"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            autoComplete="username"
          />

          <label>Password</label>
          <input
            placeholder="Password"
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password"
          />

          {/* ✅ Submit type triggers on Enter */}
          <button type="submit">Login</button>
        </form>
      </div>

      <footer className="footer-text">
        Copyright © 2025 Tata Consultancy Services
      </footer>
    </div>
  );
}

export default LoginPage;
