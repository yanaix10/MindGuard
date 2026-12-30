import axios from 'axios'

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const HF_API = (import.meta.env.VITE_HF_API_URL || '').replace(/\/$/, '')

export async function analyzeWithML(text) {
  if (!HF_API) return null
  try {
    const response = await axios.post(`${HF_API}/api/predict`, {
      data: [text],
    }, { timeout: 30000 })
    return response.data
  } catch {
    return null
  }
}

export async function callGradioAPI(fnIndex, data) {
  if (!HF_API) return null
  try {
    const response = await axios.post(`${HF_API}/run/predict`, {
      data: data,
      fn_index: fnIndex,
    }, { timeout: 30000 })
    return response.data?.data?.[0] || null
  } catch {
    return null
  }
}

export async function screenWithBackend(text) {
  if (!API_URL) return null
  try {
    const response = await axios.post(`${API_URL}/screen`, { text }, { timeout: 30000 })
    return response.data
  } catch {
    return null
  }
}

export async function chatWithBackend(message, history = []) {
  if (!API_URL) return null
  try {
    const response = await axios.post(`${API_URL}/chat`, { message, history }, { timeout: 30000 })
    return response.data
  } catch {
    return null
  }
}
