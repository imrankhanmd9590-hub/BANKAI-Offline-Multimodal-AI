package com.example.executorchllamademo

import java.util.Locale

data class FacilitySearchRequest(
    val serviceName: String,
    val mapTerm: String,
    val area: String?
)

object MedicalFacilityRouter {

    private val categories = listOf(
        Triple(
            "Emergency department",
            "A&E emergency department",
            listOf("a&e", "emergency department", "emergency room")
        ),
        Triple(
            "Urgent treatment centre",
            "urgent treatment centre",
            listOf("urgent treatment", "urgent care centre")
        ),
        Triple(
            "MRI scan centre",
            "MRI scan centre",
            listOf("mri", "एमआरआई")
        ),
        Triple(
            "CT scan centre",
            "CT scan centre",
            listOf("ct scan", "computed tomography")
        ),
        Triple(
            "Ultrasound centre",
            "ultrasound scan centre",
            listOf("ultrasound", "अल्ट्रासाउंड")
        ),
        Triple(
            "X-ray centre",
            "X-ray centre",
            listOf("x-ray", "xray")
        ),
        Triple(
            "Blood testing centre",
            "blood test phlebotomy centre",
            listOf("blood test", "phlebotomy", "रक्त परीक्षण")
        ),
        Triple(
            "Diagnostic centre",
            "community diagnostic centre",
            listOf(
                "diagnostic centre",
                "diagnostic center",
                "diagnosis centre",
                "diagnosis center",
                "community diagnostic",
                "डायग्नोस्टिक"
            )
        ),
        Triple(
            "Hospital",
            "hospital",
            listOf("hospital", "अस्पताल")
        ),
        Triple(
            "GP surgery",
            "GP surgery",
            listOf("gp surgery", "general practitioner", "family doctor")
        ),
        Triple(
            "Medical clinic",
            "medical clinic",
            listOf("medical clinic", "health clinic", "क्लिनिक")
        )
    )

    private fun validArea(raw: String): String? {
        val area = raw.trim()
            .trimEnd('.', ',', '?', '!', ' ')
            .trim()

        if (area.length !in 2..48) return null

        val words = area.split(Regex("""\s+"""))
        if (words.size !in 1..4) return null

        if (!area.all {
                it.isLetterOrDigit() ||
                it.isWhitespace() ||
                it == '-' ||
                it == '\'' ||
                it == ','
            }
        ) return null

        val lower = area.lowercase(Locale.ROOT)

        if (lower in setOf(
                "me", "here", "my area", "my location",
                "my house", "nearby", "the area", "somewhere"
            )
        ) return null

        if (Regex(
                """\b(pain|fever|symptoms|because|since|bleeding|rash|headache|dizziness|nausea|vomiting|unwell|diagnosis|results)\b""",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(area)
        ) return null

        return area
    }

    private fun extractArea(text: String): String? {
        val match = Regex(
            """(?i)\b(?:near|in|around|at|within)\s+""" +
                """([\p{L}\p{N}\s,'-]{2,48})\s*[?.!]*\s*$"""
        ).find(text) ?: return null

        return validArea(match.groupValues[1])
    }

    fun completeArea(
        previous: FacilitySearchRequest?,
        reply: String
    ): FacilitySearchRequest? {
        if (previous == null || previous.area != null) {
            return null
        }

        val trimmed = reply.trim()

        val explicitArea = Regex(
            """(?i)^(?:in|near|around|at|postcode)\s+(.+)$"""
        ).matchEntire(trimmed)?.groupValues?.get(1)

        val ukPostcode = Regex(
            """(?i)^[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}$"""
        )

        val candidate = when {
            explicitArea != null -> explicitArea
            ukPostcode.matches(trimmed) -> trimmed
            else -> return null
        }

        val area = validArea(candidate) ?: return null
        return previous.copy(area = area)
    }

    fun parse(text: String): FacilitySearchRequest? {
        val query = text.trim()
        if (query.isEmpty()) return null

        val normalized = query.lowercase(Locale.ROOT)

        val category = categories.firstOrNull { item ->
            item.third.any { keyword ->
                normalized.contains(keyword)
            }
        } ?: return null

        val searchPhrase = Regex(
            """\b(find|locate|search|nearest|nearby|closest|where|""" +
                """show|looking for)\b""",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(query)

        val nearPhrase = Regex(
            """\b(near|around|within)\b""",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(query)

        val hindiSearch = listOf(
            "खोज", "ढूंढ", "ढूँढ", "कहाँ", "कहां", "पास", "नजदीक"
        ).any { normalized.contains(it) }

        val area = extractArea(query)

        if (
            !searchPhrase &&
            !nearPhrase &&
            !hindiSearch &&
            area == null
        ) {
            return null
        }

        return FacilitySearchRequest(
            serviceName = category.first,
            mapTerm = category.second,
            area = area
        )
    }

    fun mapQuery(request: FacilitySearchRequest): String? {
        val area = request.area ?: return null
        return "${request.mapTerm} near $area, UK"
    }

    fun response(
        request: FacilitySearchRequest,
        language: String
    ): String {
        if (language == "hi") {
            if (request.area == null) {
                return (
                    "मैं ${request.serviceName} खोजने में मदद कर सकता हूँ। " +
                    "कृपया अपना शहर या पोस्टकोड बताइए, जैसे: in Cambridge। " +
                    "BANKAI यह तय नहीं करता कि कौन-सा टेस्ट चिकित्सकीय रूप से ज़रूरी है। " +
                    "जानलेवा आपातस्थिति में 999 और अन्य तत्काल " +
                    "चिकित्सकीय सलाह के लिए NHS 111 से संपर्क करें।"
                )
            }

            return (
                "आपके बताए स्थान ${request.area} के आसपास " +
                "${request.serviceName} के लिए मैप खोज तैयार है। " +
                "ऊपर Map बटन दबाएँ। " +
                "यह सत्यापित अस्पताल सूची नहीं है। " +
                "सेवा, रेफरल, समय और उपलब्धता की पुष्टि केंद्र से करें। " +
                "मैप के लिए इंटरनेट या डाउनलोड किया हुआ मैप डेटा चाहिए हो सकता है। " +
                "आपातस्थिति में 999 और तत्काल सलाह के लिए NHS 111।"
            )
        }

        if (request.area == null) {
            return (
                "I can help you look for a ${request.serviceName}. " +
                "Which UK town or postcode should I search? " +
                "For example, reply: in Cambridge. " +
                "BANKAI cannot determine whether a particular medical test " +
                "is necessary. For life-threatening emergencies call 999; " +
                "for other urgent medical advice use NHS 111."
            )
        }

        return (
            "Map search prepared for ${request.serviceName} " +
            "around ${request.area}. Tap Map in the chat toolbar " +
            "to search using an installed maps app. " +
            "This is not a verified healthcare directory: confirm " +
            "the service, referral requirements, opening hours and " +
            "availability with the provider before travelling. " +
            "Map results may require internet access or downloaded map data. " +
            "For life-threatening emergencies call 999; " +
            "for other urgent medical advice use NHS 111."
        )
    }
}
