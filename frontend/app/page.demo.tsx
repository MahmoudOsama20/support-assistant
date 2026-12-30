import { RecordedChat, type Recording } from "@/components/recorded-chat";
import recording from "@/demo/answers.json"; // python -m service.record_demo writes it

export default function DemoPage() {
  return <RecordedChat recording={recording as unknown as Recording} />;
}
