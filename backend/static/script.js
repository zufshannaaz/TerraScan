// static/script.js
// Assumes Chart.js and jsPDF are loaded in HTML

function el(id){ return document.getElementById(id); }

const UPLOAD_BTN = el("uploadBtn");
const fileInput = el("imageInput");
const loader = el("loader");
const statusMsg = el("statusMsg");
const resultSection = el("resultSection");
const predictionText = el("predictionText");
const tipsSection = el("tipsSection");
const chartCanvas = el("parameterChart");

let chartInstance = null;

function showLoader(msg = "Processing..."){
  loader.style.display = "inline-block";
  statusMsg.innerText = msg;
  resultSection.style.display = "none";
}

function hideLoader(){
  loader.style.display = "none";
}

function drawChart(values){
  const ideal = [80, 60, 80, 1.5, 7];
  const detected = [values.N, values.P, values.K, values.OC, values.pH];
  if(chartInstance) chartInstance.destroy();

  chartInstance = new Chart(chartCanvas.getContext("2d"), {
    type: "bar",
    data: {
      labels: ["N", "P", "K", "OC%", "pH"],
      datasets: [
        { label: "Detected Values", data: detected },
        { label: "Ideal Values", data: ideal }
      ]
    },
    options: {
      responsive: true,
      scales: { y: { beginAtZero: true } }
    }
  });
}

function displayPrediction(data) {
    document.getElementById("resultSection").style.display = "block";

    document.getElementById("predictionText").innerHTML = `
        <p><strong>Soil Type:</strong> ${data.soil_type}</p>
        <p><strong>Confidence:</strong> ${(data.confidence * 100).toFixed(2)}%</p>
        <p><strong>Taluk:</strong> ${data.taluk}</p>
        <p><strong>District:</strong> ${data.district}</p>
        <p><strong>Coordinates:</strong> ${data.lat}, ${data.lon}</p>
    `;

    drawChart(data);

    // Suggestions
    if (data.suggestions && data.suggestions.length > 0) {
        tipsSection.innerHTML = `
            <h3>🧑‍🌾 Suggestions</h3>
            <ul>${data.suggestions.map(s => `<li>${s}</li>`).join("")}</ul>
        `;
    } else {
        tipsSection.innerHTML = "<p>No suggestions available.</p>";
    }

    // Save to recent history
    saveResult(data);
}

async function sendRequest(formData){
  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const result = await res.json();
    hideLoader();
    if(res.status !== 200 || result.error){
      statusMsg.innerText = "❌ " + (result.error || "Prediction failed");
      return;
    }

    statusMsg.innerText = "✅ Prediction Complete!";
    // display
    displayPrediction(result);

    // Save lastPrediction and push to results (keep only 5)
    localStorage.setItem("lastPrediction", JSON.stringify(result));
    const all = JSON.parse(localStorage.getItem("soilResults") || "[]");
    all.push(Object.assign({}, result, { date: new Date().toLocaleString() }));
    // keep only last 20 full history but we will display last 5; trim store to 50
    while(all.length > 50) all.shift();
    localStorage.setItem("soilResults", JSON.stringify(all));

  } catch(err){
    hideLoader();
    statusMsg.innerText = "❌ " + err.message;
  }
}

function saveResult(data) {
    window.lastPrediction = data;

    let history = JSON.parse(localStorage.getItem("soilResults") || "[]");
    data.date = new Date().toLocaleString();
    history.push(data);
    localStorage.setItem("soilResults", JSON.stringify(history));
}

// on load: show lastPrediction if exists
window.addEventListener("load", () => {
  const last = JSON.parse(localStorage.getItem("lastPrediction"));
  if(last) {
    statusMsg.innerText = "✅ Last prediction loaded.";
    displayPrediction(last);
  } else {
    resultSection.style.display = "none";
  }
});

window.restoreLastPrediction = function () {
    let history = JSON.parse(localStorage.getItem("soilResults") || "[]");
    if (history.length === 0) return;

    // Take the most recent entry
    let last = history[history.length - 1];
    window.lastPrediction = last;

    // Display again without new upload
    displayPrediction(last);
}

// upload handler
document.getElementById("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if(!fileInput.files || fileInput.files.length === 0){
    alert("Please choose an image file.");
    return;
  }

  showLoader("Uploading and analyzing image...");

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  // get geolocation (if available)
  if(navigator.geolocation){
    navigator.geolocation.getCurrentPosition(async (pos) => {
      formData.append("lat", pos.coords.latitude);
      formData.append("lon", pos.coords.longitude);
      await sendRequest(formData);
    }, async () => {
      // user denied or error
      await sendRequest(formData);
    }, { enableHighAccuracy: true, timeout: 5000 });
  } else {
    await sendRequest(formData);
  }
});

// Download report
document.getElementById("downloadReport").addEventListener("click", async function () {
    const { jsPDF } = window.jspdf;

    const pdf = new jsPDF("p", "mm", "a4");

    // PAGE BORDER
    pdf.setDrawColor(0, 128, 0);
    pdf.setLineWidth(2);
    pdf.rect(5, 5, 200, 287); // outer border

    // TITLE
    pdf.setFontSize(20);
    pdf.setTextColor(0, 102, 0);
    pdf.text("Soil Health Report", 70, 20);

    // ADD UPLOADED IMAGE
    let imageFile = document.getElementById("imageInput").files[0];
    if (imageFile) {
        const reader = new FileReader();
        reader.onload = function(e) {
            pdf.addImage(e.target.result, "JPEG", 60, 30, 90, 70); // center image
            pdf.setFontSize(12);

            // AFTER IMAGE → TEXT DETAILS
            insertTextContent();
        };
        reader.readAsDataURL(imageFile);
    } else {
        insertTextContent();
    }

    function insertTextContent() {
        let y = 110;

        pdf.setTextColor(0, 0, 0);
        pdf.setFontSize(14);
        pdf.text(`Soil Type: ${window.lastPrediction.soil_type}`, 20, y); y += 8;
        pdf.text(`Confidence: ${(window.lastPrediction.confidence * 100).toFixed(2)}%`, 20, y); y += 8;
        pdf.text(`Taluk: ${window.lastPrediction.taluk}`, 20, y); y += 8;
        pdf.text(`District: ${window.lastPrediction.district}`, 20, y); y += 8;
        pdf.text(`Coordinates: ${window.lastPrediction.lat}, ${window.lastPrediction.lon}`, 20, y); y += 10;

        pdf.text("Nutrient Values:", 20, y); y += 8;
        pdf.text(`N: ${window.lastPrediction.N}`, 30, y); y += 8;
        pdf.text(`P: ${window.lastPrediction.P}`, 30, y); y += 8;
        pdf.text(`K: ${window.lastPrediction.K}`, 30, y); y += 8;
        pdf.text(`OC%: ${window.lastPrediction.OC}`, 30, y); y += 8;
        pdf.text(`pH: ${window.lastPrediction.pH}`, 30, y); y += 12;

        // SUGGESTIONS
        pdf.setFontSize(14);
        pdf.text("Suggestions:", 20, y); y += 8;
        pdf.setFontSize(12);
        window.lastPrediction.suggestions.forEach(s => {
            pdf.text(`• ${s}`, 25, y);
            y += 7;
        });

        pdf.save("Soil_Report.pdf");
    }
});

// View recent results
document.getElementById("viewRecent").addEventListener("click", () => {
  window.location.href = "/results_page";
});

// New image button (when user wants to predict another)
document.getElementById("predictNewBtn").addEventListener("click", () => {
  // clear file input, hide last result
  fileInput.value = "";
  resultSection.style.display = "none";
  statusMsg.innerText = "";
});
