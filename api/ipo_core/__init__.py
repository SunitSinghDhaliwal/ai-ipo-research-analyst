"""
Deterministic core shared by the full server and the Vercel function.

Standard library only, so it fits in a serverless bundle and can be tested
without models, API keys or a vector store. It lives under api/ because Vercel
only ships that folder.
"""
