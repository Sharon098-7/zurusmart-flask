const chat = document.getElementById("chat");
const input = document.getElementById("userInput");

function addMessage(text, sender) {
    const div = document.createElement("div");
    div.className = "msg " + sender;
    div.textContent = text;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
}

function sendMessage() {
    const msg = input.value.trim();
    if (!msg) return;
    addMessage(msg, "user");

    let payload = {};
    if (msg.toLowerCase().includes("recommend")) {
        payload = { user_id: null, preferences: msg };
        fetch("/recommend", {
            method: "POST",
            headers: {"Content-Type":"application/json"},
            body: JSON.stringify(payload)
        }).then(res=>res.json())
          .then(data=>{
              data.recommendations.forEach(r=>{
                  addMessage(`${r.name} (Score: ${r.score.toFixed(2)})`, "bot");
              });
          });
    } else {
        payload = { question: msg };
        fetch("/qa", {
            method: "POST",
            headers: {"Content-Type":"application/json"},
            body: JSON.stringify(payload)
        }).then(res=>res.json())
          .then(data=>{
              addMessage(data.message, "bot");
          });
    }

    input.value = "";
}
