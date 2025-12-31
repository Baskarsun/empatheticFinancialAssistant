import React from "react";
import { BrowserRouter as Router, Routes, Route } from "react-router-dom";
import LoginPage from "./Components/Login/Login";
import ChatInterface from "./Components/ChatInterface"; // Create this component

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<LoginPage />} />
        <Route path="/ChatInterface" element={<ChatInterface />} />
      </Routes>
    </Router>
  );
}

export default App;
