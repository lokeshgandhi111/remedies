const express = require("express");
const axios = require("axios");
const cors = require("cors");

const app = express();
app.use(cors());
app.use(express.json());

app.post("/api/remedy", async (req, res) => {
	try {
		const { symptoms } = req.body;

		const response = await axios.post("http://localhost:5005/predict", {
			symptoms,
		});

		res.json(response.data);
	} catch (error) {
		console.error(error.message);
		res.status(500).json({ error: "ML service unavailable" });
	}
});

app.listen(3010, () => {
	console.log("Node server running on port 3010");
});
