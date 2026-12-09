import { connectAuthEmulator, type Auth } from "firebase/auth";
import { connectFirestoreEmulator, type Firestore } from "firebase/firestore";

export const emulatorConfig = { apiKey: "demo-key", projectId: "demo-research" };

export function connectFirebaseEmulators(auth: Auth, firestore: Firestore) {
  connectAuthEmulator(auth, "http://127.0.0.1:9099");
  connectFirestoreEmulator(firestore, "127.0.0.1", 8080);
}
