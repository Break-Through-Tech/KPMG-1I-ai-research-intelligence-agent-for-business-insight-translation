import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import AuthGate from "./AuthGate";
import { demoMode } from "./firebase";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {demoMode ? <App uid="local-demo" /> : (
      <AuthGate>
        {(user) => <App key={user.uid} uid={user.uid} />}
      </AuthGate>
    )}
  </React.StrictMode>,
);
