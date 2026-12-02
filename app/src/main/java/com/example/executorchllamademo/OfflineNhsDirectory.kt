package com.example.executorchllamademo

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.os.Looper
import java.io.File
import java.security.MessageDigest
import java.util.Locale

data class NhsSite(
    val odsCode: String,
    val name: String,
    val address: String,
    val town: String,
    val postcode: String,
    val telephone: String?,
    val cdcCoded: Boolean,
    val otherOdsCodes: List<String> = emptyList()
)

object OfflineNhsDirectory {

    private const val ASSET =
        "bankai_nhs_sites_20261118.sqlite"

    private const val SHA256 =
        "f6b5e8096161e406c0180e6192d12aad95eff718f432e6b6e29a89a6404cebed"

    const val ATTRIBUTION =
        "Source: NHS England Organisation Data Service, " +
        "ets dataset downloaded 18 November 2026. " +
        "Contains public sector information licensed under " +
        "the Open Government Licence v3.0."

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")

        file.inputStream().use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }

        return digest.digest().joinToString("") {
            "%02x".format(it)
        }
    }

    @Synchronized
    private fun databaseFile(context: Context): File {
        val destination = File(context.filesDir, ASSET)

        if (destination.exists()) {
            check(sha256(destination) == SHA256) {
                "Offline NHS database integrity mismatch"
            }
            return destination
        }

        val temporary = File(
            context.filesDir,
            "$ASSET.${System.nanoTime()}.tmp"
        )

        try {
            context.assets.open(ASSET).use { input ->
                temporary.outputStream().use { output ->
                    input.copyTo(output)
                    output.flush()
                }
            }

            check(sha256(temporary) == SHA256) {
                "Packaged NHS database integrity mismatch"
            }

            check(temporary.renameTo(destination)) {
                "Could not install offline NHS database"
            }

            return destination
        } finally {
            if (temporary.exists()) temporary.delete()
        }
    }

    // Must be called from a background thread.
    // Searches exact town or complete postcode; not distance ranked.
    fun search(
        context: Context,
        request: FacilitySearchRequest,
        limit: Int = 8
    ): List<NhsSite> {
        check(Looper.myLooper() != Looper.getMainLooper()) {
            "NHS database queries must run off the UI thread"
        }

        require(limit in 1..20)

        val area = request.area?.trim().orEmpty()

        if (area.length !in 2..48) return emptyList()

        val typeCondition = when (request.serviceName) {
            "Hospital" ->
                "UPPER(name) LIKE '%HOSPITAL%'"

            "Diagnostic centre" ->
                "facility_type = 'community_diagnostic_centre'"

            else -> return emptyList()
        }

        val sql = """
            SELECT
                ods_code,
                name,
                address_line1,
                address_line2,
                address_line3,
                town,
                postcode,
                telephone,
                facility_type
            FROM facility
            WHERE (
                town = ? COLLATE NOCASE
                OR REPLACE(UPPER(postcode), ' ', '') = ?
            )
            AND $typeCondition
            ORDER BY name, ods_code
            LIMIT 250
        """.trimIndent()

        val postcode = area.uppercase(Locale.ROOT)
            .replace(" ", "")

        val found = LinkedHashMap<String, NhsSite>()
        val file = databaseFile(context)

        SQLiteDatabase.openDatabase(
            file.absolutePath,
            null,
            SQLiteDatabase.OPEN_READONLY
        ).use { db ->

            db.rawQuery(
                sql,
                arrayOf(area, postcode)
            ).use { cursor ->

                while (cursor.moveToNext()) {
                    val code = cursor.getString(0)
                    val name = cursor.getString(1)

                    val street = listOf(
                        cursor.getString(2),
                        cursor.getString(3),
                        cursor.getString(4)
                    ).filterNot {
                        it.isNullOrBlank()
                    }.joinToString(", ")

                    val town = cursor.getString(5)
                    val sitePostcode = cursor.getString(6)

                    val phone = cursor.getString(7)
                        ?.takeIf { it.isNotBlank() }

                    val isCdc =
                        cursor.getString(8) ==
                            "community_diagnostic_centre"

                    val compactName =
                        name.uppercase(Locale.ROOT)
                            .filter { it.isLetterOrDigit() }

                    val compactPostcode =
                        sitePostcode.uppercase(Locale.ROOT)
                            .replace(" ", "")

                    // Explicit alias verified against the NHS
                    // source records in Step 221.
                    // Never merge records by postcode alone.
                    val groupingName = if (
                        compactPostcode == "CB28AF" &&
                        compactName ==
                            "NUFFEILDHEALTHCAMBRIDGEHOSPITAL"
                    ) {
                        "NUFFIELDHEALTHCAMBRIDGEHOSPITAL"
                    } else {
                        compactName
                    }

                    val key = "$groupingName|$compactPostcode"

                    val candidate = NhsSite(
                        odsCode = code,
                        name = name,
                        address = street,
                        town = town,
                        postcode = sitePostcode,
                        telephone = phone,
                        cdcCoded = isCdc
                    )

                    val existing = found[key]

                    if (existing == null) {
                        found[key] = candidate
                    } else {
                        // Prefer the correctly spelled source
                        // record when both variants exist.
                        val preferCandidate =
                            existing.name.equals(
                                "NUFFEILD HEALTH CAMBRIDGE HOSPITAL",
                                ignoreCase = true
                            ) &&
                            candidate.name.equals(
                                "NUFFIELD HEALTH CAMBRIDGE HOSPITAL",
                                ignoreCase = true
                            )

                        val preferred =
                            if (preferCandidate) candidate
                            else existing

                        val allCodes = (
                            listOf(existing.odsCode) +
                            existing.otherOdsCodes +
                            listOf(candidate.odsCode)
                        ).distinct()

                        found[key] = preferred.copy(
                            otherOdsCodes = allCodes.filter {
                                it != preferred.odsCode
                            }
                        )
                    }
                }
            }
        }

        return found.values.take(limit)
    }
}
