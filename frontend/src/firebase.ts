import { initializeApp } from "firebase/app";
import { getAuth, type Auth } from "firebase/auth";
import { getFirestore } from "firebase/firestore";
import { connectFirebaseEmulators, emulatorConfig } from "./firebaseEmulators";

export const demoMode = import.meta.env.DEV &&
  import.meta.env.VITE_LOCAL_DEMO === "true" &&
  window.location.hostname === "127.0.0.1";

const firebaseConfig = {
  apiKey: import.meta.env.VITE_FIREBASE_API_KEY,
  authDomain: import.meta.env.VITE_FIREBASE_AUTH_DOMAIN,
  projectId: import.meta.env.VITE_FIREBASE_PROJECT_ID,
  appId: import.meta.env.VITE_FIREBASE_APP_ID,
};

// Missing settings must not crash the page. AuthGate explains what to add.
const app = demoMode ? null : __USE_FIREBASE_EMULATORS__
  ? initializeApp(emulatorConfig)
  : firebaseConfig.apiKey &&
  firebaseConfig.authDomain &&
  firebaseConfig.projectId &&
  firebaseConfig.appId
    ? initializeApp(firebaseConfig)
    : null;

export const fbAuth: Auth | null = app ? getAuth(app) : null;
export const fbFirestore = app ? getFirestore(app) : null;

if (__USE_FIREBASE_EMULATORS__ && fbAuth && fbFirestore) {
  connectFirebaseEmulators(fbAuth, fbFirestore);
}
