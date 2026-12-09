import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import AuthGate from "./AuthGate";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <AuthGate>
      {(user) => <App key={user.uid} uid={user.uid} />}
    </AuthGate>
  </React.StrictMode>,
);
